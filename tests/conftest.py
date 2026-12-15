import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def tiny(tmp_path_factory, cfg):
    """Маленький контрольный набор: 6 дней по 300 заказов, обученный комплект v1."""
    from data.generate import make_load, make_orders
    from src.features import FEATURES, asof_table, build_features
    from src.train import conformal_q, make_ladder, save_bundle

    c = {**cfg, "data": {**cfg["data"], "days": 6, "orders_per_day": 300}}
    rng = np.random.default_rng(cfg["seed"])
    load = make_load(c, rng)
    orders, hidden = make_orders(c, rng, load)
    d = tmp_path_factory.mktemp("data")
    orders.to_csv(d / "orders.csv", index=False)
    load.to_csv(d / "load_updates.csv", index=False)
    table = asof_table(load)
    frame = build_features(orders, table).assign(y=orders.delivery_hours.to_numpy())
    model = make_ladder(cfg["seed"])[1][2].fit(frame[FEATURES], frame.y)
    result = {"name": "linear", "model": model}
    bdir = tmp_path_factory.mktemp("bundle") / "v1"
    save_bundle(bdir, "v1", result, conformal_q(model, frame, 0.9), frame, {}, cfg, d)
    return {"orders": orders, "load": load, "table": table, "frame": frame, "bundle_dir": bdir,
            "hidden": hidden, "cfg": c}
