# Итоговый проект: прогноз срока доставки в сервисе

```sh
pip install -r requirements.txt
pytest -q                    
python -m src.run_all                 
python -m uvicorn src.service:create_app --factory   
```

- **Задача:** обещание срока при оформлении заказа, MAE + недооценка, p95 ≤ 100 мс при 20 запросах/с — [report.md](reports/report.md#пояснения-к-выбору).
- **Данные:** генератор с seed 2026, формула и распределения в [config.yaml](configs/config.yaml), скрытые поля в `data/hidden.csv` — [generate.py](data/generate.py).
- **Запуск:** команды выше; отдельные шаги `python -m data.generate`, `python -m src.train` и т. д. — [run_all.py](src/run_all.py).
- **Обучение:** границы выборок и исключённые незрелые строки, лестница, манифест с версиями и хешами — [split.json](reports/split.json), [ladder.csv](reports/ladder.csv), [manifest.json](artifacts/v1/manifest.json).
- **Оценка:** медиана против модели, ДИ разности, срезы, покрытие интервала — [offline.json](reports/offline.json), [slices.csv](reports/slices.csv).
- **Производительность:** стенд, нагрузка, до/после кеша, сырые замеры — [bench.json](reports/bench.json), [bench_raw.csv](reports/bench_raw.csv).
- **Выпуск:** тень → канарейка 20% → перевод или автооткат — [replay.py](src/replay.py), журналы `reports/rollout_*.jsonl`.
- **Эксплуатация:** сигналы, зрелость меток, инцидент, переобучение — [incident.jsonl](reports/incident.jsonl), [retrain.json](reports/retrain.json).
- **Ограничения:** проверено симуляцией; реальная польза — только A/B-тест — [report.md](reports/report.md#пояснения-к-выбору).

Воспроизвести инцидент: `python -m src.monitor` (поломка контракта и сдвиг состава) и `python -m src.replay` (откат). Данные не лежат в архиве: их пересоздаёт `python -m data.generate`, контрольные суммы — в манифесте.
