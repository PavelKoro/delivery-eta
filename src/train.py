"""Лестница моделей с одним протоколом, выбор на valid, интервал на второй части valid.

python -m src.train  ->  artifacts/v1 (выбранная), artifacts/v2 (кандидат для выпуска),
                         reports/ladder.csv, reports/split.json
"""
import json
import pickle
import platform
import time
from importlib.metadata import version as pkg_version

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from src.common import ROOT, code_sha256, git_commit, load_config, sha256, write_json
from src.features import FEATURES, NUMERIC, SCHEMA, asof_table, build_features, read_data, split

PACKAGES = ["numpy", "pandas", "scikit-learn", "joblib", "pyyaml", "fastapi", "pydantic", "uvicorn"]


def make_ladder(seed):
    """Ступени: что исправляет следующая — см. reports/report.md."""
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    linear = ColumnTransformer([("num", numeric, NUMERIC),
                                ("wh", OneHotEncoder(handle_unknown="ignore"), ["warehouse_id"])])
    trees = ColumnTransformer([("num", SimpleImputer(strategy="median"), NUMERIC),
                               ("wh", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                     unknown_value=-1), ["warehouse_id"])])
    return [
        ("median", 0, DummyRegressor(strategy="median")),
        ("linear", 1, Pipeline([("prep", linear), ("model", LinearRegression())])),
        ("boosting", 2, Pipeline([("prep", trees), ("model", HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.1, random_state=seed))])),
    ]


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def under(y, p):
    """Ошибка недооценки: насколько в среднем привезли позже прогноза."""
    return float(np.mean(np.maximum(y - p, 0)))


def predict_ms(model, row, n=200):
    with threadpool_limits(limits=1):
        model.predict(row)  # прогрев
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            model.predict(row)
            times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def evaluate(name, complexity, model, train, valid_a):
    model.fit(train[FEATURES], train.y)
    p = np.clip(model.predict(valid_a[FEATURES]), 1, 168)
    return {"name": name, "complexity": complexity, "n_valid": len(valid_a),
            "mae": mae(valid_a.y, p), "under": under(valid_a.y, p),
            "predict_ms": predict_ms(model, valid_a[FEATURES].iloc[:1]),
            "model_bytes": len(pickle.dumps(model, protocol=5)), "model": model}


def choose(results, tolerance, max_ms):
    best = min(r["mae"] for r in results)
    ok = [r for r in results if r["mae"] <= best + tolerance and r["predict_ms"] <= max_ms]
    if not ok:
        raise ValueError("ни одна модель не проходит допуск качества и задержки")
    return min(ok, key=lambda r: r["complexity"])


def conformal_q(model, valid_b, level):
    """Сплит-конформный интервал: квантиль |y - ŷ| на отдельной части valid."""
    r = np.abs(valid_b.y - np.clip(model.predict(valid_b[FEATURES]), 1, 168))
    n = len(r)
    return float(np.quantile(r, min(1.0, np.ceil((n + 1) * level) / n)))


def save_bundle(path, version, result, q, train, info, cfg, data_dir):
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(result["model"], path / "model.joblib")
    manifest = {
        "version": version, "model": result["name"], "schema": SCHEMA, "features": FEATURES,
        "interval_level": cfg["interval"], "interval_q": round(q, 4),
        "fallback_hours": float(train.y.median()), "fallback_load": float(train.load.median()),
        "known_warehouses": sorted(train.warehouse_id.unique()),
        "model_sha256": sha256(path / "model.joblib"),
        "data_sha256": {f: sha256(data_dir / f) for f in ["orders.csv", "load_updates.csv"]},
        "config_sha256": sha256(ROOT / "configs" / "config.yaml"),
        "code_sha256": code_sha256(), "git": git_commit(), "seed": cfg["seed"],
        "split": info, "python": platform.python_version(),
        "packages": {p: pkg_version(p) for p in PACKAGES},
    }
    write_json(path / "manifest.json", manifest)
    return manifest


def main(cfg=None, data_dir=ROOT / "data"):
    cfg = cfg or load_config()
    orders, updates = read_data(data_dir)
    frame = build_features(orders, asof_table(updates))
    parts, info = split(frame, orders, cfg)
    train, valid = parts["train"], parts["valid"]
    middle = valid.order_time.min() + (valid.order_time.max() - valid.order_time.min()) / 2
    valid_a, valid_b = valid[valid.order_time < middle], valid[valid.order_time >= middle]
    info["valid"]["select_rows"], info["valid"]["interval_rows"] = len(valid_a), len(valid_b)
    write_json(ROOT / "reports" / "split.json", info)

    results = [evaluate(n, c, m, train, valid_a) for n, c, m in make_ladder(cfg["seed"])]
    chosen = choose(results, cfg["ladder"]["tolerance_mae"], cfg["ladder"]["max_predict_ms"])
    pd.DataFrame([{k: v for k, v in r.items() if k != "model"} | {"chosen": r is chosen}
                  for r in results]).round(4).to_csv(ROOT / "reports" / "ladder.csv", index=False)
    # кандидат для учебного выпуска: лучшая из остальных не-константных ступеней
    other = min((r for r in results if r is not chosen and r["complexity"] > 0), key=lambda r: r["mae"])
    for version, r in [("v1", chosen), ("v2", other)]:
        q = conformal_q(r["model"], valid_b, cfg["interval"])
        save_bundle(ROOT / "artifacts" / version, version, r, q, train, info, cfg, data_dir)
    print(json.dumps({r["name"]: round(r["mae"], 3) for r in results}), "->", chosen["name"])


if __name__ == "__main__":
    main()
