"""Офлайн-оценка на закрытом тесте: простое решение (медиана) против выбранной модели.

python -m src.evaluate  ->  reports/offline.json, reports/slices.csv
"""
import numpy as np
import pandas as pd

from src.common import ROOT, load_config, write_json
from src.features import asof_table, build_features, read_data, split
from src.model import Bundle


def block_bootstrap(frame, a, b, n_boot, seed):
    """Парный бутстрэп разности MAE(a) - MAE(b); единица пересэмплирования — день."""
    day = frame.order_time.dt.floor("D").to_numpy()
    err_a, err_b = np.abs(frame.y - a), np.abs(frame.y - b)
    g = pd.DataFrame({"day": day, "a": err_a, "b": err_b}).groupby("day").agg(["sum", "count"])
    sa, sb, cnt = g[("a", "sum")].to_numpy(), g[("b", "sum")].to_numpy(), g[("a", "count")].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cnt), (n_boot, len(cnt)))
    diffs = (sa[idx].sum(1) - sb[idx].sum(1)) / cnt[idx].sum(1)
    point = float(err_a.mean() - err_b.mean())
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"diff": point, "ci95": [float(lo), float(hi)], "days": int(len(cnt))}


def metrics(y, eta, lo=None, hi=None):
    out = {"n": int(len(y)), "mae": float(np.mean(np.abs(y - eta))),
           "under": float(np.mean(np.maximum(y - eta, 0)))}
    if hi is not None:
        out["coverage90"] = float(np.mean((y >= lo) & (y <= hi)))
        out["width"] = float(np.mean(hi - lo))
        out["late_share"] = float(np.mean(y > hi))  # обещание = верхняя граница: опоздали
    return out


def main(cfg=None, data_dir=ROOT / "data"):
    cfg = cfg or load_config()
    orders, updates = read_data(data_dir)
    frame = build_features(orders, asof_table(updates))
    parts, _ = split(frame, orders, cfg)
    test = parts["test"]
    bundle = Bundle("artifacts/v1")
    eta, promise = bundle.predict(test)
    lo = np.clip(eta - bundle.q, 1, 168)
    base = np.full(len(test), bundle.manifest["fallback_hours"])
    hidden = pd.read_csv(data_dir / "hidden.csv").set_index("order_id").loc[test.order_id]
    report = {
        "test_rows": len(test), "test_days": int(test.order_time.dt.floor("D").nunique()),
        "baseline_median": metrics(test.y.to_numpy(), base),
        "model": metrics(test.y.to_numpy(), eta, lo, promise) | {"version": bundle.version,
                                                             "name": bundle.manifest["model"]},
        "noise_floor_mae": float(np.mean(np.abs(hidden.noise))),  # скрытый шум: лучше не бывает
        "diff_mae_baseline_minus_model": block_bootstrap(test, base, eta, cfg["bootstrap"]["n"], cfg["seed"]),
    }
    rows = []
    for name, query in cfg["slices"].items():
        mask = test.eval(query).to_numpy()
        s = test[mask]
        m = metrics(s.y.to_numpy(), eta[mask], lo[mask], promise[mask])
        boot = block_bootstrap(s, base[mask], eta[mask], cfg["bootstrap"]["n"], cfg["seed"])
        rows.append({"slice": name, **m, "baseline_mae": metrics(s.y.to_numpy(), base[mask])["mae"],
                     "diff": boot["diff"], "ci_lo": boot["ci95"][0], "ci_hi": boot["ci95"][1]})
    rows.append({"slice": "all", **report["model"], "baseline_mae": report["baseline_median"]["mae"],
                 "diff": report["diff_mae_baseline_minus_model"]["diff"],
                 "ci_lo": report["diff_mae_baseline_minus_model"]["ci95"][0],
                 "ci_hi": report["diff_mae_baseline_minus_model"]["ci95"][1]})
    pd.DataFrame(rows).drop(columns=["version", "name"], errors="ignore").round(4).to_csv(
        ROOT / "reports" / "slices.csv", index=False)
    write_json(ROOT / "reports" / "offline.json", report)
    print(pd.DataFrame(rows)[["slice", "n", "mae", "baseline_mae", "coverage90", "width"]].round(3))


if __name__ == "__main__":
    main()
