"""Выпуск, откат, мониторинг, переобучение."""
import shutil

import numpy as np
import pandas as pd
import pytest

from src.model import Bundle
from src.monitor import contract_ok, psi
from src.replay import decide, route, window_health
from src.retrain import gate

R = {"min_n": 200, "max_error_rate": 0.01, "p95_budget_ms": 100}


def health(err, lat=10, n=500):
    return window_health(np.random.default_rng(0).random(n) < err, np.full(n, lat), R)


def test_route_is_stable_and_has_share():
    users = [f"u{i}" for i in range(5000)]
    first = [route(u, 0.2) for u in users]
    assert first == [route(u, 0.2) for u in users]
    assert 0.17 < np.mean(first) < 0.23


def test_rollback_needs_two_bad_windows_in_a_row():
    assert decide([health(0.05)], R) is None
    assert decide([health(0.05), health(0.0)], R) is None
    assert "error_rate" in decide([health(0.05), health(0.05)], R)


def test_small_window_is_not_a_success():
    small = health(0.0, n=50)
    assert small["status"] == "insufficient"
    assert decide([health(0.05), small], R) is None  # и не провал, и не успех


def test_latency_rule():
    assert "p95" in decide([health(0.0, lat=150), health(0.0, lat=150)], R)


def test_rollback_returns_compatible_bundle(tiny, tmp_path):
    """После отката модель, преобразования и манифест из одного комплекта и дают те же прогнозы."""
    from src.features import build_features
    frame = build_features(tiny["orders"].iloc[:50], tiny["table"])
    before = Bundle(tiny["bundle_dir"]).predict(frame)[0]
    v2 = tmp_path / "v2"
    shutil.copytree(tiny["bundle_dir"], v2)
    (v2 / "model.joblib").write_bytes((v2 / "model.joblib").read_bytes() + b"x")  # сломанный v2
    with pytest.raises(ValueError):
        Bundle(v2)
    restored = Bundle(tiny["bundle_dir"])
    assert restored.version == "v1" and restored.manifest["schema"] == "delivery-v1"
    assert np.allclose(restored.predict(frame)[0], before)


def test_contract_catches_meters():
    ok = {"order_id": "o", "user_id": "u", "warehouse_id": "W01", "distance_km": 120.0,
          "rain": 0, "order_time": pd.Timestamp("2026-01-01")}
    assert contract_ok([ok, ok | {"distance_km": 120000.0}]).tolist() == [True, False]


def test_psi_sees_shift_but_not_same_distribution():
    rng = np.random.default_rng(0)
    ref = rng.lognormal(5.3, 0.8, 20000)
    assert psi(ref, rng.lognormal(5.3, 0.8, 5000)) < 0.05
    assert psi(ref, np.r_[rng.lognormal(5.3, 0.8, 3000), rng.uniform(600, 1000, 2000)]) > 0.2


def test_bad_candidate_keeps_current(tiny, tmp_path):
    from src.features import build_features
    frame = build_features(tiny["orders"], tiny["table"]).assign(y=tiny["orders"].delivery_hours.to_numpy())
    current = Bundle(tiny["bundle_dir"])
    bad = tmp_path / "bad"
    shutil.copytree(tiny["bundle_dir"], bad)
    cand = Bundle(bad)
    cand.version = "bad"
    cand.model.predict = lambda X: np.full(len(X), 100.0)  # явно плохая модель
    _, checks, passed = gate(current, cand, frame, {"max_mae_increase": 0.1, "min_coverage": 0.88}, 20)
    assert not passed and not checks["mae"]
