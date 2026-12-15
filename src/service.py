"""Сервис прогноза срока доставки.

python -m uvicorn src.service:create_app --factory   ->  http://127.0.0.1:8000/docs

Поведение при сбоях (зафиксировано заранее, проверено в tests/test_service.py):
- пропуск обязательного поля, лишнее поле, неверный тип/диапазон -> 422, прогноза нет;
- неизвестный склад -> 200, загрузка = медиана train, degraded, reason=unknown_warehouse;
- хранилище не ответило за store_timeout_ms -> 200, медиана train, reason=feature_timeout;
- по складу ещё нет данных -> 200, медиана train, reason=feature_missing;
- в работе больше max_inflight запросов -> 503 queue_full; клиент показывает
  стандартный срок fallback_hours из манифеста (он есть в /health).
"""
import asyncio
import os
import time
from datetime import datetime

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.common import load_config
from src.features import asof_table, read_data, OnlineStore
from src.model import Bundle


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    warehouse_id: str = Field(pattern=r"^W[0-9]{2}$")
    distance_km: float = Field(ge=0, le=1000)
    rain: int = Field(ge=0, le=1)
    order_time: datetime


class SlowStore:
    """Имитация сетевого хранилища: задержка и возможная недоступность."""

    def __init__(self, store, delay_ms=0.0):
        self.store, self.delay_ms = store, delay_ms

    async def get(self, warehouse_id, t):
        await asyncio.sleep(self.delay_ms / 1000)
        return self.store.get(warehouse_id, t)


class CachedStore:
    """Оптимизация: кеш загрузки склада на ttl секунд времени заказа.

    Значение из кеша может устареть на ttl, но никогда не берётся из будущего.
    """

    def __init__(self, store, ttl_s):
        self.store, self.ttl = store, ttl_s
        self.cache = {}

    async def get(self, warehouse_id, t):
        hit = self.cache.get(warehouse_id)
        if hit and 0 <= (t - hit[0]).total_seconds() <= self.ttl:
            return hit[1]
        value = await self.store.get(warehouse_id, t)
        self.cache[warehouse_id] = (t, value)
        return value


async def get_load(store, bundle, order, timeout_ms):
    m = bundle.manifest
    if order.warehouse_id not in m["known_warehouses"]:
        return m["fallback_load"], ["unknown_warehouse"]
    try:
        value = await asyncio.wait_for(store.get(order.warehouse_id, order.order_time), timeout_ms / 1000)
    except asyncio.TimeoutError:
        return m["fallback_load"], ["feature_timeout"]
    if value is None:
        return m["fallback_load"], ["feature_missing"]
    return value, []


def create_app(cfg=None, bundle=None, store=None):
    cfg = cfg or load_config()
    s = cfg["service"]
    bundle = bundle or Bundle(os.environ.get("MODEL_DIR", s["version_dir"]))
    if store is None:
        _, updates = read_data()
        store = SlowStore(OnlineStore(asof_table(updates)), s["store_delay_ms"])
        ttl = float(os.environ.get("CACHE_TTL_S", "0"))
        if ttl > 0:
            store = CachedStore(store, ttl)
    app = FastAPI()
    app.state.inflight = 0

    @app.get("/health")
    def health():
        return {"model_version": bundle.version, "fallback_hours": bundle.manifest["fallback_hours"]}

    @app.post("/predict")
    async def predict(order: Order):
        if app.state.inflight >= s["max_inflight"]:
            return JSONResponse({"detail": "queue_full"}, status_code=503)
        app.state.inflight += 1
        try:
            start = time.perf_counter()
            load, reasons = await get_load(store, bundle, order, s["store_timeout_ms"])
            row = order.model_dump(include={"distance_km", "rain", "warehouse_id"}) | {"load": load}
            eta, promise = bundle.predict_rows([row])
            return {"order_id": order.order_id, "model_version": bundle.version,
                    "eta_hours": round(float(eta[0]), 2), "promise_hours": round(float(promise[0]), 2),
                    "degraded": bool(reasons), "reasons": reasons,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 3)}
        finally:
            app.state.inflight -= 1

    return app
