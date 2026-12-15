"""Признаки на момент прогноза (point-in-time) и разбиение по времени.

Загрузка склада берётся из последнего обновления, которое УЖЕ ПОСТУПИЛО
(arrival_time <= t). Среди поступивших берём самое свежее по event_time:
позднее обновление старого события не должно затирать более новое.
Одна и та же таблица используется офлайн (обучение) и онлайн (сервис).
"""
import bisect

import numpy as np
import pandas as pd

from src.common import HOUR, ROOT, period_bounds

FEATURES = ["distance_km", "rain", "load", "warehouse_id"]
NUMERIC = ["distance_km", "rain", "load"]
HIDDEN = ["true_load", "expected_hours", "noise"]  # только для проверки качества
SCHEMA = "delivery-v1"


def read_data(data_dir=ROOT / "data"):
    orders = pd.read_csv(data_dir / "orders.csv",
                         parse_dates=["order_time", "arrival_time", "delivered_at", "label_ready_at"])
    updates = pd.read_csv(data_dir / "load_updates.csv", parse_dates=["event_time", "arrival_time"])
    return orders, updates


def asof_table(updates):
    """По каждому складу: момент поступления -> самое свежее известное значение загрузки."""
    u = updates.sort_values(["warehouse_id", "arrival_time", "event_time"]).copy()
    u["known_event"] = u.groupby("warehouse_id").event_time.cummax()
    best = u.set_index(["warehouse_id", "event_time"]).load
    u["known_load"] = best.loc[list(zip(u.warehouse_id, u.known_event))].to_numpy()
    return u[["warehouse_id", "arrival_time", "known_event", "known_load"]].reset_index(drop=True)


def load_asof(table, warehouse_ids, times):
    """Загрузка на момент times (NaN, если по складу ещё ничего не поступило)."""
    q = pd.DataFrame({"warehouse_id": warehouse_ids, "t": pd.to_datetime(times)})
    q["_i"] = np.arange(len(q))
    m = pd.merge_asof(q.sort_values("t"), table.sort_values("arrival_time"),
                      left_on="t", right_on="arrival_time", by="warehouse_id",
                      direction="backward", allow_exact_matches=True)
    return m.sort_values("_i").known_load.to_numpy()


def build_features(orders, table):
    out = orders[["order_id", "user_id", "order_time", "warehouse_id", "distance_km", "rain"]].copy()
    out["load"] = load_asof(table, orders.warehouse_id, orders.order_time)
    return out


def add_labels(frame, orders, as_of, cohort_hours):
    """Метка известна, только если когорта закрыта (order_time + 169 ч <= as_of).

    Незакрытые строки не превращаются в нули и не берутся частично:
    иначе в последних днях остались бы одни быстрые доставки (смещение).
    """
    y = orders.set_index("order_id").loc[frame.order_id]
    closed = (frame.order_time + cohort_hours * HOUR <= as_of).to_numpy()
    ready = (y.label_ready_at <= as_of).to_numpy()
    if (closed & ~ready).any():
        raise ValueError("когорта закрыта, а метки не готовы: проверь cohort_hours")
    frame = frame.copy()
    frame["y"] = np.where(closed, y.delivery_hours.to_numpy(), np.nan)
    return frame


def split(frame, orders, cfg):
    """train/valid размечаются на момент начала теста, test — после закрытия его когорт."""
    hours = cfg["label"]["cohort_hours"]
    parts, info = {}, {}
    test_start, test_end = period_bounds(cfg, "test")
    for name, as_of in [("train", test_start), ("valid", test_start), ("test", test_end + hours * HOUR)]:
        a, b = period_bounds(cfg, name)
        part = frame[(frame.order_time >= a) & (frame.order_time < b)]
        part = add_labels(part, orders, as_of, hours)
        immature = int(part.y.isna().sum())
        parts[name] = part[part.y.notna()].reset_index(drop=True)
        info[name] = {"from": str(a), "to": str(b), "labels_as_of": str(as_of),
                      "rows": len(parts[name]), "excluded_immature": immature}
    return parts, info


class OnlineStore:
    """Онлайн-хранилище загрузки складов поверх той же as-of таблицы."""

    def __init__(self, table):
        self.data = {}
        for w, g in table.groupby("warehouse_id"):
            g = g.sort_values("arrival_time")
            self.data[w] = (list(g.arrival_time), list(g.known_load))

    def get(self, warehouse_id, t):
        if warehouse_id not in self.data:
            return None
        times, loads = self.data[warehouse_id]
        i = bisect.bisect_right(times, pd.Timestamp(t)) - 1
        return None if i < 0 else float(loads[i])


def to_frame(rows):
    """Строки запроса -> DataFrame с колонками по ИМЕНИ, в порядке FEATURES."""
    return pd.DataFrame(rows)[FEATURES]
