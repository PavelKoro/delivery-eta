"""Полный прогон: данные -> обучение -> оценка -> замер -> выпуск -> мониторинг -> обновление -> отчёт.

python -m src.run_all [--skip-bench]
"""
import sys
import time

from data import generate
from src import benchmark, evaluate, monitor, replay, report, retrain, train
from src.common import load_config

STEPS = [("generate", generate.main), ("train", train.main), ("evaluate", evaluate.main),
         ("benchmark", benchmark.main), ("replay", replay.main), ("monitor", monitor.main),
         ("retrain", retrain.main), ("report", report.main)]


def main():
    cfg = load_config()
    for name, step in STEPS:
        if name == "benchmark" and "--skip-bench" in sys.argv:
            continue
        t0 = time.perf_counter()
        print(f"== {name}")
        step(cfg) if name != "report" else step()
        print(f"   {time.perf_counter() - t0:.1f} с")


if __name__ == "__main__":
    main()
