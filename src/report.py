"""Собирает reports/report.md из сохранённых результатов (все цифры — из файлов reports/)."""
import json

import pandas as pd

from src.common import ROOT, load_config

R = ROOT / "reports"


def j(name):
    return json.loads((R / name).read_text(encoding="utf-8"))





def _md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


NOTES = """
## Пояснения к выбору

- **Контракт задачи.** Решение принимается при оформлении заказа: покупателю показываем
  обещанный срок = верхняя граница 90% интервала. Модель знает только расстояние, дождь, склад
  и загрузку склада, которая поступила до момента заказа. Главная метрика — MAE в часах, отдельно
  недооценка (опоздание хуже раннего привоза) и доля опозданий относительно обещания.
- **Лестница.** Медиана не учитывает заказ вообще. Линейная модель добавляет зависимость от
  расстояния, загрузки и дождя. Бустинг мог бы поймать нелинейность и взаимодействия, но
  генератор линейный, выигрыша нет, поэтому оставлена линейная модель. Нейросеть не нужна:
  линейная модель уже почти на уровне скрытого шума.
- **Предотвращённые утечки.** (1) Загрузка склада берётся по `arrival_time`, а не только по
  `event_time`: обновление, пришедшее после заказа, не видно (`tests/test_time.py`).
  (2) Последние дни выборки не берутся частично: в них успели закрыться только быстрые
  доставки, и модель училась бы на заниженных сроках. Исключаем незакрытые когорты целиком.
- **Оптимизация.** Кеш загрузки склада на 60 с времени заказа: значение может устареть
  максимум на минуту (обновления раз в 10 мин) и никогда не берётся из будущего. Ускоряет
  сервис, а не вызов модели: вызов модели измерен отдельно.
- **Выпуск.** Поток 5 000 заказов в сутки, поэтому окно 6 ч и минимум 200 запросов вместо
  «1 000 в минуту». Окно с меньшим числом запросов не считается ни успехом, ни провалом.
- **Мониторинг.** PSI по 6-часовым окнам давал ложные тревоги по загрузке (суточный цикл),
  поэтому сдвиг считается по скользящим 24 ч. Сначала проверяется контракт и пропуски, потом
  сдвиг, качество — только по закрытым когортам.
- **Ограничения.** Данные синтетические, задержка в потоке выпуска имитирована (замер по HTTP —
  в разделе производительности), один стенд. Пользу для покупателей показывает только A/B-тест.
"""


def main():
    cfg = load_config()
    split, off, ladder = j("split.json"), j("offline.json"), pd.read_csv(R / "ladder.csv")
    man = j("../artifacts/v1/manifest.json")
    rollout, retrain = j("rollout.json"), j("retrain.json")
    incident = [json.loads(x) for x in (R / "incident.jsonl").read_text(encoding="utf-8").splitlines()]
    d = off["diff_mae_baseline_minus_model"]
    out = [
        "# Отчёт: прогноз срока доставки (учебный проект, синтетические данные)",
        f"\nВерсия кода: commit `{man['git']['commit']}` (dirty={man['git']['dirty']}), "
        f"code_sha256 `{man['code_sha256'][:16]}…`, seed {man['seed']}. Таблицы собраны `src/report.py`.",
        "\n## Данные и границы выборок\n",
        _md(pd.DataFrame([{"выборка": k, **v} for k, v in split.items()]).fillna("")),
        "\nМетки берутся только из закрытых когорт: `order_time + 169 ч <= момент разметки`. "
        "Незакрытые строки исключаются целиком (`excluded_immature`), а не заполняются нулём.",
        "\n## Лестница моделей (valid, первая половина)\n", _md(ladder),
        f"\nВыбрана `{ladder[ladder.chosen].name.iloc[0]}`: самая простая из моделей, у которых MAE не хуже "
        f"лучшей больше чем на {cfg['ladder']['tolerance_mae']} ч и вызов не дольше "
        f"{cfg['ladder']['max_predict_ms']} мс.",
        "\n## Закрытый тест\n",
        f"Строк {off['test_rows']}, дней {off['test_days']}. Медиана: MAE {off['baseline_median']['mae']:.3f} ч. "
        f"Модель {off['model']['name']}: MAE {off['model']['mae']:.3f} ч, недооценка {off['model']['under']:.3f} ч, "
        f"покрытие 90% интервала {off['model']['coverage90']:.3f} при ширине {off['model']['width']:.2f} ч, "
        f"опоздания относительно обещания {off['model']['late_share']:.3f}. "
        f"Скрытый шум генератора даёт нижнюю границу MAE {off['noise_floor_mae']:.3f} ч.",
        f"\nРазность MAE(медиана) − MAE(модель) = {d['diff']:.3f} ч, 95% ДИ "
        f"[{d['ci95'][0]:.3f}; {d['ci95'][1]:.3f}] (парный бутстрэп по {d['days']} дням).\n",
        _md(pd.read_csv(R / "slices.csv").round(3)),
    ]
    if (R / "bench.json").exists():
        b = j("bench.json")
        rows = [{"вариант": k, **{x: round(v[x], 2) if isinstance(v[x], float) else v[x]
                                 for x in ["n", "errors", "client_p50_ms", "client_p95_ms", "server_p95_ms"]},
                 "RSS, МБ": round(b["rss_mb"][k] or 0, 1), "MAE": round(b["quality_mae_same_requests"][k], 3)}
                for k, v in b["service"].items()]
        out += ["\n## Производительность\n", f"{b['machine']}. Нагрузка: {b['load']}.\n", _md(pd.DataFrame(rows)),
                "\nВызов модели отдельно (1 строка, 1 поток):\n",
                _md(pd.DataFrame([{"версия": k, **{x: round(y, 3) for x, y in v.items()}}
                                  for k, v in b["model_call"].items()])),
                f"\nМаксимальная разница прогнозов с кешем и без: {b['max_abs_diff_eta']} ч. "
                "Сырые замеры: `reports/bench_raw.csv`."]
    out += ["\n## Выпуск: тень, канарейка, откат\n",
            _md(pd.DataFrame([{"сценарий": k, "итог": v["final_state"],
                               "решение": (v["decision"] or {}).get("reason", (v["decision"] or {}).get("event")),
                               "время": (v["decision"] or {}).get("time"), "восстановление": v["recovered"]}
                              for k, v in rollout.items()])),
            "\nЖурналы: `reports/rollout_ok.jsonl`, `reports/rollout_errors.jsonl`, `reports/rollout_slow.jsonl`.",
            "\n## Мониторинг и инцидент\n",
            _md(pd.DataFrame([{"время": e["time"], "сигнал": e["signal"],
                               "наблюдений": e.get("observations", ""),
                               "решение": e.get("decision", "")} for e in incident])),
            "\nОкна: `reports/monitor_windows.csv`; качество по когортам: `reports/quality_cohorts.csv`.",
            "\n## Переобучение\n",
            _md(pd.DataFrame([{"модель": k, **{x: round(y, 3) if isinstance(y, float) else y for x, y in v.items()}}
                              for k, v in retrain["results"].items()])),
            f"\nПроверки: {retrain['checks']}. Решение: {retrain['decision']}."]
    out.append(NOTES)
    (R / "report.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("reports/report.md")


if __name__ == "__main__":
    main()
