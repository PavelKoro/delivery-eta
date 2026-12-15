"""Учебный выпуск v2 на воспроизводимом потоке: тень -> канарейка -> перевод или откат.

python -m src.replay  ->  reports/rollout_<сценарий>.jsonl (журнал), reports/rollout.json
Сценарии: ok (кандидат здоров), errors (ошибки у кандидата), slow (нарушение бюджета задержки).
Прогнозы считаются настоящими комплектами v1/v2; ошибки и задержка имитируются (seed).
"""
import hashlib
import json

import numpy as np
import pandas as pd

from src.common import DAY, HOUR, ROOT, load_config, period_bounds, write_json
from src.features import asof_table, build_features, read_data
from src.model import Bundle


def route(user_id, share):
    """Устойчивое назначение: один пользователь всегда в одной группе."""
    bucket = int.from_bytes(hashlib.sha256(user_id.encode()).digest()[:8], "big")
    return bucket < share * 2**64


def window_health(errors, latency, r):
    """'insufficient' — мало запросов: окно не считается ни успехом, ни провалом."""
    n = len(errors)
    if n < r["min_n"]:
        return {"n": n, "status": "insufficient"}
    err, p95 = float(np.mean(errors)), float(np.quantile(latency, 0.95))
    return {"n": n, "error_rate": round(err, 4), "p95_ms": round(p95, 1),
            "bad_errors": err > r["max_error_rate"], "bad_latency": p95 > r["p95_budget_ms"],
            "status": "ok"}


def decide(history, r):
    """Откат, если 2 последних окна подряд достаточны и плохи по одному правилу."""
    last = history[-2:]
    if len(last) == 2 and all(h["status"] == "ok" for h in last):
        if all(h["bad_errors"] for h in last):
            return f"rollback: error_rate > {r['max_error_rate']} в 2 окнах подряд"
        if all(h["bad_latency"] for h in last):
            return f"rollback: p95 > {r['p95_budget_ms']} мс в 2 окнах подряд"
    return None


def stream_frame(cfg):
    orders, updates = read_data()
    a, b = period_bounds(cfg, "stream")
    o = orders[(orders.order_time >= a) & (orders.order_time < b)].reset_index(drop=True)
    return build_features(o, asof_table(updates)), a


def simulate(frame, start, cfg, scenario, preds):
    r = cfg["rollout"]
    fault = r["faults"][scenario]
    rng = np.random.default_rng(cfg["seed"])
    n = len(frame)
    lat = {v: rng.lognormal(np.log(r["base_latency_ms"]), 0.3, n) for v in ["v1", "v2"]}
    err = {v: rng.random(n) < r["base_error_rate"] for v in ["v1", "v2"]}
    canary_start = start + r["shadow_days"] * DAY
    broken = (frame.order_time >= canary_start + fault.get("fault_after_hours", 0) * HOUR).to_numpy()
    if "error_rate" in fault:
        err["v2"] |= broken & (rng.random(n) < fault["error_rate"])
    if "extra_ms" in fault:
        lat["v2"] = lat["v2"] + broken * fault["extra_ms"]
    in_canary = np.array([route(u, r["canary_share"]) for u in frame.user_id])

    log, state, history, recovery = [], "shadow", [], []

    def event(t, name, **kw):
        log.append({"time": str(t), "event": name, **kw})

    def bundle_info(v):
        m = Bundle(f"artifacts/{v}").manifest
        return {"version": m["version"], "model": m["model"], "schema": m["schema"],
                "model_sha256": m["model_sha256"][:12]}

    event(start, "start_shadow", active=bundle_info("v1"), shadow=bundle_info("v2"))
    w = r["window_hours"] * HOUR
    t = start
    while t < frame.order_time.max():
        idx = ((frame.order_time >= t) & (frame.order_time < t + w)).to_numpy()
        if state == "shadow":
            h = window_health(err["v2"][idx], lat["v2"][idx], r)
            diff = float(np.mean(np.abs(preds["v2"][idx] - preds["v1"][idx])))
            event(t + w, "shadow_window", v2=h, mean_abs_diff_hours=round(diff, 3), decisions_from="v1")
            if t + w >= canary_start:
                bad = h["status"] != "ok" or h["bad_errors"] or h["bad_latency"] or diff > 2
                state = "stopped" if bad else "canary"
                event(t + w, "start_canary" if not bad else "stop_after_shadow", share=r["canary_share"])
        elif state == "canary":
            c = idx & in_canary
            h = window_health(err["v2"][c], lat["v2"][c], r)
            history.append(h)
            event(t + w, "canary_window", v2=h, v1=window_health(err["v1"][idx & ~in_canary],
                                                                 lat["v1"][idx & ~in_canary], r))
            reason = decide(history, r)
            if reason:
                state = "rolled_back"
                event(t + w, "rollback", reason=reason, active=bundle_info("v1"))
            elif t + w >= canary_start + r["canary_days"] * DAY:
                good = [x for x in history if x["status"] == "ok"]
                if len(good) >= 4 and not any(x["bad_errors"] or x["bad_latency"] for x in good[-2:]):
                    state = "promoted"
                    event(t + w, "promote", active=bundle_info("v2"))
                else:
                    state = "rolled_back"
                    event(t + w, "rollback", reason="недостаточно здоровых окон канарейки",
                          active=bundle_info("v1"))
        elif state == "rolled_back" and len(recovery) < 2:
            h = window_health(err["v1"][idx], lat["v1"][idx], r)
            recovery.append(h)
            event(t + w, "recovery_window", v1=h)
            if len(recovery) == 2:
                ok = all(x["status"] == "ok" and not x["bad_errors"] and not x["bad_latency"] for x in recovery)
                event(t + w, "recovered" if ok else "not_recovered")
        t += w
    return log, state


def main(cfg=None):
    cfg = cfg or load_config()
    frame, start = stream_frame(cfg)
    preds = {v: Bundle(f"artifacts/{v}").predict(frame)[0] for v in ["v1", "v2"]}
    summary = {}
    for scenario in cfg["rollout"]["faults"]:
        log, state = simulate(frame, start, cfg, scenario, preds)
        path = ROOT / "reports" / f"rollout_{scenario}.jsonl"
        path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in log), encoding="utf-8")
        key = [e for e in log if e["event"] in ("promote", "rollback", "stop_after_shadow")]
        summary[scenario] = {"final_state": state, "decision": key[0] if key else None,
                             "recovered": any(e["event"] == "recovered" for e in log)}
    write_json(ROOT / "reports" / "rollout.json", summary)
    print({k: v["final_state"] for k, v in summary.items()})


if __name__ == "__main__":
    main()
