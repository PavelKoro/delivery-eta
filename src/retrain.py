"""Один локальный цикл обновления модели с допуском кандидата.

python -m src.retrain  ->  reports/retrain.json, artifacts/v3 (только если кандидат прошёл)
План: источник меток — заказы с закрытой когортой (order_time + 169 ч <= сейчас);
запуск — раз в неделю или после сигнала дрейфа; решение принимает владелец модели;
прошедший кандидат идёт в тень и канарейку (src/replay.py), прежний комплект v1
остаётся в artifacts/ и возвращается откатом.
"""
import shutil

import numpy as np

from src.common import DAY, ROOT, load_config, period_bounds, write_json
from src.features import asof_table, build_features, read_data, add_labels
from src.model import Bundle
from src.train import conformal_q, make_ladder, mae, predict_ms, save_bundle


def gate(current, candidate, holdout, r, max_ms):
    """Кандидат обязан пройти те же ограничения качества и сервиса, что и текущая модель."""
    res = {}
    for name, b in [("current", current), ("candidate", candidate)]:
        eta, hi = b.predict(holdout)
        lo = np.clip(eta - b.q, 1, 168)
        res[name] = {"version": b.version, "mae": mae(holdout.y, eta),
                     "coverage90": float(np.mean((holdout.y >= lo) & (holdout.y <= hi))),
                     "predict_ms": predict_ms(b.model, holdout[current.manifest["features"]].iloc[:1])}
    c, k = res["current"], res["candidate"]
    checks = {"mae": k["mae"] <= c["mae"] + r["max_mae_increase"],
              "coverage": k["coverage90"] >= r["min_coverage"],
              "latency": k["predict_ms"] <= max_ms}
    return res, checks, all(checks.values())


def main(cfg=None, data_dir=ROOT / "data"):
    cfg = cfg or load_config()
    r = cfg["retrain"]
    orders, updates = read_data(data_dir)
    frame = build_features(orders, asof_table(updates))
    _, stream_end = period_bounds(cfg, "stream")
    as_of = stream_end + cfg["label"]["cohort_hours"] * np.timedelta64(1, "h")  # метки потока созрели
    holdout_start = stream_end - r["holdout_days"] * DAY
    calib_start = holdout_start - 3 * DAY
    train_start = calib_start - 42 * DAY  # скользящее окно 6 недель
    labeled = add_labels(frame[(frame.order_time >= train_start) & (frame.order_time < stream_end)],
                         orders, as_of, cfg["label"]["cohort_hours"]).dropna(subset=["y"])
    train = labeled[labeled.order_time < calib_start]
    calib = labeled[(labeled.order_time >= calib_start) & (labeled.order_time < holdout_start)]
    holdout = labeled[labeled.order_time >= holdout_start]

    current = Bundle("artifacts/v1")
    name = current.manifest["model"]
    model = dict((n, m) for n, _, m in make_ladder(cfg["seed"]))[name].fit(train[current.manifest["features"]], train.y)
    tmp = ROOT / "artifacts" / "_candidate"
    info = {"train": [str(train_start), str(calib_start)], "calib": [str(calib_start), str(holdout_start)],
            "holdout": [str(holdout_start), str(stream_end)], "labels_as_of": str(as_of),
            "rows": {"train": len(train), "calib": len(calib), "holdout": len(holdout)}}
    save_bundle(tmp, "v3", {"name": name, "model": model}, conformal_q(model, calib, cfg["interval"]),
                train, info, cfg, data_dir)
    candidate = Bundle(tmp)
    res, checks, passed = gate(current, candidate, holdout, r, cfg["ladder"]["max_predict_ms"])
    if passed:
        shutil.rmtree(ROOT / "artifacts" / "v3", ignore_errors=True)
        tmp.rename(ROOT / "artifacts" / "v3")
        decision = "v3 прошёл допуск -> тень и канарейка; v1 остаётся в работе до перевода"
    else:
        shutil.rmtree(tmp)
        decision = "кандидат не прошёл допуск -> в работе остаётся v1"
    report = {"trigger": "сигнал дрейфа distance_km + плановый недельный запуск", "data": info,
              "results": res, "checks": checks, "passed": passed, "decision": decision,
              "owner": "владелец модели (автор проекта)", "rollback": "artifacts/v1 + src/replay.py"}
    write_json(ROOT / "reports" / "retrain.json", report)
    print(decision, {k: round(v["mae"], 3) for k, v in res.items()})


if __name__ == "__main__":
    main()
