"""Время: признаки на момент прогноза, зрелость меток, границы выборок, скрытые поля."""
import numpy as np
import pandas as pd
import pytest

from src.common import period_bounds
from src.features import FEATURES, HIDDEN, OnlineStore, add_labels, asof_table, build_features, load_asof

T = pd.Timestamp("2026-01-01 12:00")


def updates(rows):
    return pd.DataFrame(rows, columns=["warehouse_id", "event_time", "arrival_time", "load"])


def test_only_arrived_updates_are_visible():
    u = updates([("W00", T - pd.Timedelta("30min"), T - pd.Timedelta("20min"), 0.3),
                 ("W00", T - pd.Timedelta("10min"), T + pd.Timedelta("5min"), 0.9)])  # ещё не пришло
    assert load_asof(asof_table(u), ["W00"], [T])[0] == 0.3


def test_late_event_does_not_change_historical_prediction():
    base = [("W00", T - pd.Timedelta("30min"), T - pd.Timedelta("29min"), 0.3),
            ("W00", T - pd.Timedelta("10min"), T - pd.Timedelta("9min"), 0.5)]
    before = load_asof(asof_table(updates(base)), ["W00"], [T])[0]
    # старое событие пришло через 3 часа после прогноза
    late = base + [("W00", T - pd.Timedelta("20min"), T + pd.Timedelta("3h"), 0.99)]
    after = load_asof(asof_table(updates(late)), ["W00"], [T])[0]
    assert before == after == 0.5


def test_late_old_event_does_not_overwrite_newer_value():
    u = updates([("W00", T - pd.Timedelta("10min"), T - pd.Timedelta("9min"), 0.5),
                 ("W00", T - pd.Timedelta("60min"), T - pd.Timedelta("1min"), 0.1)])  # опоздало
    assert load_asof(asof_table(u), ["W00"], [T])[0] == 0.5


def test_online_store_matches_offline(tiny):
    store = OnlineStore(tiny["table"])
    o = tiny["orders"].sample(200, random_state=0)
    online = [store.get(w, t) for w, t in zip(o.warehouse_id, o.order_time)]
    offline = load_asof(tiny["table"], o.warehouse_id, o.order_time)
    assert np.allclose(np.array(online, dtype=float), offline, equal_nan=True)


def test_immature_labels_are_unknown_not_zero(tiny):
    o = tiny["orders"]
    frame = build_features(o, tiny["table"])
    as_of = o.order_time.min() + pd.Timedelta(days=8)
    labeled = add_labels(frame, o, as_of, 169)
    closed = frame.order_time + pd.Timedelta(hours=169) <= as_of
    assert labeled.y[~closed].isna().all()           # незрелые = неизвестно
    assert labeled.y[closed].notna().all() and (labeled.y[closed] > 0).all()


def test_periods_are_sequential_and_disjoint(cfg):
    names = ["train", "valid", "test", "stream"]
    bounds = [period_bounds(cfg, n) for n in names]
    for (a1, b1), (a2, b2) in zip(bounds, bounds[1:]):
        assert a1 < b1 <= a2 < b2


def test_hidden_fields_not_in_features(tiny):
    assert not set(HIDDEN) & set(FEATURES)
    assert not set(HIDDEN) & set(tiny["orders"].columns)
