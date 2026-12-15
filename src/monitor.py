"""Мониторинг потока: немедленные сигналы отдельно от качества с задержкой меток.

python -m src.monitor  ->  reports/monitor_windows.csv, reports/quality_cohorts.csv,
                            reports/incident.jsonl (журнал инцидента)
В поток внесены: поломка контракта (часть клиентов шлёт метры вместо км) и смена
состава заказов (больше дальних маршрутов, задана в генераторе).
"""
import json

import numpy as np
import pandas as pd
from pydantic import ValidationError

from src.common import DAY, HOUR, ROOT, load_config, period_bounds, write_json
from src.features import NUMERIC, asof_table, build_features, read_data, split
from src.model import Bundle
from src.service import Order


def psi(ref, cur, bins=10):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, edges)[0] / len(ref) + 1e-6
    b = np.histogram(cur, edges)[0] / len(cur) + 1e-6
    return float(np.sum((b - a) * np.log(b / a)))


def contract_ok(rows):
    """Та же схема Order, что в сервисе."""
    ok = []
    for r in rows:
        try:
            Order.model_validate(r)
            ok.append(True)
        except ValidationError:
            ok.append(False)
    return np.array(ok)


def inject_contract_break(frame, start, cfg):
    """С from_day по to_day доля share запросов приходит с расстоянием в метрах."""
    b = cfg["monitor"]["contract_break"]
    rng = np.random.default_rng(cfg["seed"] + 1)
    t = frame.order_time
    hit = ((t >= start + b["from_day"] * DAY) & (t < start + b["to_day"] * DAY)).to_numpy()
    hit &= rng.random(len(frame)) < b["share"]
    sent = frame.copy()
    sent.loc[hit, "distance_km"] = sent.loc[hit, "distance_km"] * 1000
    return sent, hit


def quality_by_cohort(frame, eta, q, orders, as_of, hours):
    y = orders.set_index("order_id").loc[frame.order_id]
    rows = []
    for day, g in frame.assign(eta=eta).groupby(frame.order_time.dt.floor("D")):
        yy = y.loc[g.order_id]
        ready = float((yy.label_ready_at <= as_of).mean())
        closed = day + DAY + hours * HOUR <= as_of  # вся дневная когорта закрыта
        row = {"cohort": str(day.date()), "n": len(g), "label_ready_share": round(ready, 3),
               "closed": closed, "long_share": round(float((g.distance_km > 600).mean()), 3)}
        if closed:
            err = yy.delivery_hours.to_numpy() - g.eta.to_numpy()
            row |= {"mae": round(float(np.mean(np.abs(err))), 3),
                    "late_share": round(float(np.mean(err > q)), 4)}
        rows.append(row)
    return pd.DataFrame(rows)


def main(cfg=None):
    cfg = cfg or load_config()
    m, hours = cfg["monitor"], cfg["label"]["cohort_hours"]
    orders, updates = read_data()
    table = asof_table(updates)
    frame = build_features(orders, table)
    parts, _ = split(frame, orders, cfg)
    ref = parts["train"]
    start, end = period_bounds(cfg, "stream")
    stream = frame[(frame.order_time >= start) & (frame.order_time < end)].reset_index(drop=True)
    sent, _ = inject_contract_break(stream, start, cfg)
    rows = [{"order_id": r.order_id, "user_id": r.user_id, "warehouse_id": r.warehouse_id,
             "distance_km": r.distance_km, "rain": int(r.rain), "order_time": r.order_time}
            for r in sent.itertuples()]
    valid = contract_ok(rows)
    bundle = Bundle("artifacts/v1")  # после отката в работе v1

    windows, incident, open_alerts = [], [], set()
    w = m["window_hours"] * HOUR
    t = start
    while t < end:
        idx = ((sent.order_time >= t) & (sent.order_time < t + w)).to_numpy()
        good = idx & valid
        g = sent[good]
        row = {"window_end": str(t + w), "n": int(idx.sum()),
               "contract_violation_rate": round(float(1 - valid[idx].mean()), 4),
               "missing_load_share": round(float(g.load.isna().mean()), 4),
               "label_ready_share": round(float((orders.set_index("order_id").loc[g.order_id]
                                                 .label_ready_at <= t + w).mean()), 3)}
        # сдвиг считаем по скользящим 24 ч: у загрузки суточный цикл, и 6-часовое окно
        # против train давало ложные тревоги (PSI до 4.9 без всякого сдвига)
        day = sent[((sent.order_time >= t + w - DAY) & (sent.order_time < t + w)).to_numpy() & valid]
        row["n_drift"] = len(day)
        full_day = t + w - DAY >= start  # первые сутки потока: выборка неполная, не считаем
        for col in NUMERIC:
            row[f"psi_{col}"] = round(psi(ref[col].dropna(), day[col].dropna()), 3) if full_day else np.nan
        windows.append(row)

        def alert(kind, **kw):
            if kind not in open_alerts:
                open_alerts.add(kind)
                incident.append({"time": str(t + w), "signal": kind, **kw})

        if row["contract_violation_rate"] > m["contract_alert"]:
            alert("contract_violation", observations=row["n"], rate=row["contract_violation_rate"],
                  check="distance_km > 1000 у части клиентов: значения ×1000 (метры)",
                  decision="ошибка данных, а не дрейф: запросы получают 422, клиент показывает "
                           "стандартный срок; задача команде клиента; модель не трогаем")
        elif "contract_violation" in open_alerts:
            open_alerts.discard("contract_violation")
            incident.append({"time": str(t + w), "signal": "contract_violation_resolved",
                             "rate": row["contract_violation_rate"]})
        for col in [c for c in NUMERIC if row[f"psi_{c}"] > m["psi_alert"]]:
            alert(f"drift_{col}", observations=row["n_drift"], psi=row[f"psi_{col}"],
                  check=f"контракт в окне нарушен у {row['contract_violation_rate']:.2%}, "
                        f"пропусков загрузки {row['missing_load_share']:.2%}: ошибки данных нет",
                  decision="сдвиг состава заказов. Это не доказательство "
                           f"падения качества: готовых меток {row['label_ready_share']:.0%}; "
                           f"ждём закрытия когорт ({hours} ч) и смотрим MAE по когортам")
        t += w

    eta, _ = bundle.predict(stream)
    as_of_now = end
    as_of_later = end + hours * HOUR
    now = quality_by_cohort(stream, eta, bundle.q, orders, as_of_now, hours)
    later = quality_by_cohort(stream, eta, bundle.q, orders, as_of_later, hours)
    shift_day = start + cfg["data"]["stream_shift"]["from_day"] * DAY
    before = later[pd.to_datetime(later.cohort) < shift_day]
    after = later[pd.to_datetime(later.cohort) >= shift_day]
    verdict = {"time": str(as_of_later), "signal": "mature_quality_check",
               "mae_before_shift": round(float(np.average(before.mae, weights=before.n)), 3),
               "mae_after_shift": round(float(np.average(after.mae, weights=after.n)), 3),
               "late_share_after_shift": round(float(np.average(after.late_share, weights=after.n)), 4)}
    verdict["decision"] = ("качество после сдвига в пределах допуска 0.1 ч: дрейф не привёл к падению; "
                           "запускаем плановый цикл переобучения с проверкой кандидата"
                           if verdict["mae_after_shift"] - verdict["mae_before_shift"] <= 0.1 else
                           "качество упало: переобучение с проверкой кандидата")
    incident.append(verdict)

    pd.DataFrame(windows).to_csv(ROOT / "reports" / "monitor_windows.csv", index=False)
    now.assign(as_of=str(as_of_now)).pipe(lambda d: pd.concat([d, later.assign(as_of=str(as_of_later))])) \
        .to_csv(ROOT / "reports" / "quality_cohorts.csv", index=False)
    (ROOT / "reports" / "incident.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in incident), encoding="utf-8")
    write_json(ROOT / "reports" / "monitor.json", {"incident": incident,
               "closed_cohorts_at_stream_end": int(now.closed.sum()), "cohorts": len(now)})
    for e in incident:
        print(e["time"], e["signal"])


if __name__ == "__main__":
    main()
