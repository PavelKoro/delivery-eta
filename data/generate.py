"""Синтетические заказы доставки, обновления загрузки складов и скрытые поля.

python -m data.generate  ->  data/orders.csv, data/load_updates.csv, data/hidden.csv
"""
import numpy as np
import pandas as pd

from src.common import DAY, ROOT, load_config, period_bounds

MIN = pd.Timedelta(minutes=1)


def make_load(cfg, rng):
    """Загрузка склада: суточный цикл + медленный шум. Сетка раз в load_update_min минут."""
    d = cfg["data"]
    start = pd.Timestamp(d["start"])
    step = d["load_update_min"]
    grid = start + pd.to_timedelta(np.arange(d["days"] * 24 * 60 // step) * step, unit="min")
    hours = (grid - start) / pd.Timedelta(hours=1)
    rows = []
    for w in range(d["warehouses"]):
        base = rng.uniform(0.3, 0.6)
        noise = np.zeros(len(grid))
        eps = rng.normal(0, 0.03, len(grid))
        for i in range(1, len(grid)):
            noise[i] = 0.97 * noise[i - 1] + eps[i]
        load = np.clip(base + 0.25 * np.sin(2 * np.pi * (hours - 12) / 24) + noise, 0, 1)
        lag = pd.to_timedelta(rng.uniform(*d["load_lag_min"], len(grid)), unit="min")
        late = rng.random(len(grid)) < d["late_share"]
        lag = lag + pd.to_timedelta(late * rng.uniform(120, 360, len(grid)), unit="min")
        rows.append(pd.DataFrame({"warehouse_id": f"W{w:02d}", "event_time": grid,
                                  "arrival_time": grid + lag, "load": load.round(4)}))
    return pd.concat(rows, ignore_index=True)


def make_orders(cfg, rng, load):
    d, f = cfg["data"], cfg["data"]["formula"]
    start = pd.Timestamp(d["start"])
    n = d["days"] * d["orders_per_day"]
    t = start + pd.to_timedelta(np.sort(rng.uniform(0, d["days"] * 86400, n)), unit="s")
    t = pd.Series(t).dt.floor("s")
    dist = np.clip(rng.lognormal(d["distance_lognorm"]["mean"], d["distance_lognorm"]["sigma"], n), 0, 1000)
    # смена состава в потоке: больше дальних маршрутов
    s = d["stream_shift"]
    shift_from = period_bounds(cfg, "stream")[0] + s["from_day"] * DAY
    long = (t >= shift_from).to_numpy() & (rng.random(n) < s["long_share"])
    dist[long] = rng.uniform(*s["long_km"], long.sum())
    orders = pd.DataFrame({
        "order_id": [f"o{i:07d}" for i in range(n)],
        "user_id": [f"u{u:05d}" for u in rng.integers(0, d["users"], n)],
        "warehouse_id": [f"W{w:02d}" for w in rng.integers(0, d["warehouses"], n)],
        "order_time": t,
        "arrival_time": t + pd.to_timedelta(rng.uniform(0, 2, n), unit="s").round("ms"),
        "distance_km": dist.round(1),
        "rain": (rng.random(n) < d["rain_share"]).astype(int),
    })
    # истинная загрузка в момент заказа (последняя точка сетки, без задержки поступления)
    true = pd.merge_asof(orders.sort_values("order_time"), load.sort_values("event_time"),
                         left_on="order_time", right_on="event_time", by="warehouse_id",
                         direction="backward")
    orders["true_load"] = true.sort_index()["load"].to_numpy()
    expected = (f["base"] + f["km"] * orders.distance_km + f["load"] * orders.true_load
                + f["rain"] * orders.rain)
    noise = rng.normal(0, f["noise_sd"], n)
    hours = np.clip(expected + noise, f["min"], f["max"])
    orders["delivery_hours"] = hours.round(3)
    orders["delivered_at"] = (orders.order_time + pd.to_timedelta(orders.delivery_hours, unit="h")).dt.floor("s")
    lag = pd.to_timedelta(rng.uniform(0, d["label_lag_max_min"], n), unit="min").round("s")
    orders["label_ready_at"] = orders.delivered_at + lag
    hidden = pd.DataFrame({"order_id": orders.order_id, "true_load": orders.true_load,
                           "expected_hours": expected.round(3), "noise": noise.round(3)})
    return orders.drop(columns="true_load"), hidden


def main(cfg=None, out_dir=ROOT / "data"):
    cfg = cfg or load_config()
    rng = np.random.default_rng(cfg["seed"])
    load = make_load(cfg, rng)
    orders, hidden = make_orders(cfg, rng, load)
    out_dir.mkdir(parents=True, exist_ok=True)
    orders.to_csv(out_dir / "orders.csv", index=False)
    load.to_csv(out_dir / "load_updates.csv", index=False)
    hidden.to_csv(out_dir / "hidden.csv", index=False)  # только для проверки качества
    print(f"orders {len(orders)}, load updates {len(load)}")


if __name__ == "__main__":
    main()
