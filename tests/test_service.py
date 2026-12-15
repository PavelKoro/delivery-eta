"""Сервис: нормальный ответ, паритет с офлайном и сбои с заранее заданным ответом."""
import asyncio

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.features import OnlineStore, build_features
from src.model import Bundle
from src.service import SlowStore, create_app

ORDER = {"order_id": "o1", "user_id": "u1", "warehouse_id": "W01", "distance_km": 100.0,
         "rain": 0, "order_time": "2026-01-03T12:00:00"}


@pytest.fixture
def make_client(tiny, cfg):
    def make(delay_ms=0, max_inflight=None):
        c = {**cfg, "service": {**cfg["service"]}}
        if max_inflight is not None:
            c["service"]["max_inflight"] = max_inflight
        store = SlowStore(OnlineStore(tiny["table"]), delay_ms)
        return TestClient(create_app(c, Bundle(tiny["bundle_dir"]), store))
    return make


def test_ok_and_version(make_client):
    r = make_client().post("/predict", json=ORDER)
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "v1" and not body["degraded"]
    assert 1 <= body["eta_hours"] <= body["promise_hours"] <= 168


def test_parity_with_offline(make_client, tiny):
    client, bundle = make_client(), Bundle(tiny["bundle_dir"])
    sample = tiny["orders"].iloc[100:130]
    offline, _ = bundle.predict(build_features(sample, tiny["table"]))
    for (_, o), expected in zip(sample.iterrows(), offline):
        req = {k: o[k] for k in ["order_id", "user_id", "warehouse_id", "distance_km", "rain"]}
        req |= {"rain": int(o.rain), "order_time": o.order_time.isoformat()}
        assert abs(client.post("/predict", json=req).json()["eta_hours"] - expected) < 0.006


def test_missing_required_field_is_422(make_client):
    bad = {k: v for k, v in ORDER.items() if k != "distance_km"}
    assert make_client().post("/predict", json=bad).status_code == 422


def test_out_of_range_and_extra_field_are_422(make_client):
    c = make_client()
    assert c.post("/predict", json=ORDER | {"distance_km": 150000}).status_code == 422  # метры
    assert c.post("/predict", json=ORDER | {"speed": 1}).status_code == 422


def test_unknown_warehouse_uses_fallback(make_client):
    body = make_client().post("/predict", json=ORDER | {"warehouse_id": "W99"}).json()
    assert body["degraded"] and body["reasons"] == ["unknown_warehouse"]


def test_field_order_does_not_matter(make_client):
    c = make_client()
    reordered = dict(reversed(list(ORDER.items())))
    assert c.post("/predict", json=ORDER).json()["eta_hours"] == c.post("/predict", json=reordered).json()["eta_hours"]


def test_bundle_uses_feature_names_not_positions(tiny):
    b = Bundle(tiny["bundle_dir"])
    frame = build_features(tiny["orders"].iloc[:20], tiny["table"])
    shuffled = frame[["load", "warehouse_id", "rain", "distance_km"]]
    assert np.allclose(b.predict(frame)[0], b.predict(shuffled)[0])


def test_store_timeout_uses_fallback(make_client, cfg):
    slow = cfg["service"]["store_timeout_ms"] * 3
    body = make_client(delay_ms=slow).post("/predict", json=ORDER).json()
    assert body["degraded"] and body["reasons"] == ["feature_timeout"]


def test_queue_full_is_503(make_client):
    assert make_client(max_inflight=0).post("/predict", json=ORDER).status_code == 503


def test_bundle_with_wrong_model_file_is_rejected(tiny, tmp_path):
    import shutil
    d = tmp_path / "broken"
    shutil.copytree(tiny["bundle_dir"], d)
    (d / "model.joblib").write_bytes(b"not a model")
    with pytest.raises(ValueError):
        Bundle(d)
