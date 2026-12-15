"""Замер задержки сервиса до/после оптимизации (кеш загрузки склада) и вызова модели.

python -m src.benchmark  ->  reports/bench_raw.csv (сырые замеры), reports/bench.json
Границы: клиентская задержка = HTTP запрос/ответ к uvicorn на localhost (признаки,
преобразования, прогноз, сериализация); серверная = внутри обработчика.
"""
import os
import pickle
import platform
import socket
import subprocess
import sys
import time

import httpx
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.common import ROOT, load_config, write_json
from src.features import asof_table, build_features, read_data, split
from src.model import Bundle


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def rss_mb(pid):
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024
    except OSError:
        return None


def make_requests(orders, n, rps):
    """Заказы из теста; время заказа идёт с шагом 1/rps, как при потоке rps запросов/с."""
    o = orders.head(n).reset_index(drop=True)
    t0 = o.order_time.iloc[0]
    return [{"order_id": r.order_id, "user_id": r.user_id, "warehouse_id": r.warehouse_id,
             "distance_km": float(r.distance_km), "rain": int(r.rain),
             "order_time": (t0 + pd.Timedelta(seconds=i / rps)).isoformat()}
            for i, r in o.iterrows()]


def run_variant(name, cache_ttl, reqs, b):
    port = free_port()
    env = os.environ | {"CACHE_TTL_S": str(cache_ttl), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.service:create_app", "--factory",
                               "--port", str(port), "--workers", "1", "--log-level", "warning"],
                              cwd=ROOT, env=env)
    rows, answers = [], []
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5) as client:
            for _ in range(100):  # ждём старта
                try:
                    client.get("/health")
                    break
                except httpx.TransportError:
                    time.sleep(0.2)
            for r in reqs[:b["warmup"]]:
                client.post("/predict", json=r)  # прогрев
            for rep in range(b["repeats"]):
                start = time.perf_counter()
                for i, r in enumerate(reqs[b["warmup"]:b["warmup"] + b["requests"]]):
                    time.sleep(max(0.0, start + i / b["rps"] - time.perf_counter()))  # ровно rps
                    t0 = time.perf_counter()
                    resp = client.post("/predict", json=r)
                    client_ms = (time.perf_counter() - t0) * 1000
                    body = resp.json()
                    rows.append({"variant": name, "repeat": rep, "i": i, "status": resp.status_code,
                                 "client_ms": client_ms, "server_ms": body.get("latency_ms")})
                    if rep == 0:
                        answers.append(body["eta_hours"])
        memory = rss_mb(server.pid)
    finally:
        server.terminate()
        server.wait()
    return rows, answers, memory


def summary(raw):
    out = {}
    for name, g in raw.groupby("variant"):
        per_rep = g.groupby("repeat").client_ms.quantile(0.95)
        out[name] = {"n": len(g), "errors": int((g.status != 200).sum()),
                     "client_p50_ms": float(g.client_ms.median()), "client_p95_ms": float(g.client_ms.quantile(0.95)),
                     "client_p95_by_repeat": [round(x, 2) for x in per_rep],
                     "server_p50_ms": float(g.server_ms.median()), "server_p95_ms": float(g.server_ms.quantile(0.95))}
    return out


def model_call(bundle, frame):
    row = frame.iloc[:1]
    with threadpool_limits(limits=1):
        for _ in range(50):
            bundle.predict(row)
        t = []
        for _ in range(500):
            t0 = time.perf_counter()
            bundle.predict(row)
            t.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": float(np.median(t)), "p95_ms": float(np.quantile(t, 0.95)),
            "bytes": len(pickle.dumps(bundle.model, protocol=5))}


def main(cfg=None):
    cfg = cfg or load_config()
    b = cfg["benchmark"]
    orders, updates = read_data()
    parts, _ = split(build_features(orders, asof_table(updates)), orders, cfg)
    test = parts["test"]
    reqs = make_requests(test, b["warmup"] + b["requests"], b["rps"])
    raw, answers, memory = [], {}, {}
    for name, ttl in [("before_no_cache", 0), ("after_cache", b["cache_ttl_s"])]:
        rows, answers[name], memory[name] = run_variant(name, ttl, reqs, b)
        raw += rows
    raw = pd.DataFrame(raw)
    raw.round(3).to_csv(ROOT / "reports" / "bench_raw.csv", index=False)
    y = test.y.iloc[b["warmup"]:b["warmup"] + b["requests"]].to_numpy()
    quality = {n: float(np.mean(np.abs(y - np.array(a)))) for n, a in answers.items()}
    report = {
        "machine": f"{platform.machine()}, {platform.system()}, Python {platform.python_version()}, "
                   f"{os.cpu_count()} CPU; на машине замера; на другой — иначе",
        "load": f"{b['rps']} запросов/с, 1 клиент, 1 воркер uvicorn, прогрев {b['warmup']}, "
                f"{b['repeats']} повторов по {b['requests']}",
        "service": summary(raw), "rss_mb": memory,
        "quality_mae_same_requests": quality,
        "max_abs_diff_eta": float(np.max(np.abs(np.array(answers["before_no_cache"])
                                               - np.array(answers["after_cache"])))),
        "model_call": {v: model_call(Bundle(f"artifacts/{v}"), test) for v in ["v1", "v2"]},
        "budget_p95_ms": cfg["service"]["p95_budget_ms"],
    }
    write_json(ROOT / "reports" / "bench.json", report)
    print({k: (round(v["client_p50_ms"], 2), round(v["client_p95_ms"], 2)) for k, v in report["service"].items()})


if __name__ == "__main__":
    main()
