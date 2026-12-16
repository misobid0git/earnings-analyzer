# Earnings Analyzer

Event study реакции акций США на квартальную отчётность: насколько цена реагирует
на неожиданную часть результата (сюрприз по EPS против консенсуса), а не на рост
прибыли как таковой. Курсовой проект «Программирование для финансистов» (ВШЭ).

Полное ТЗ: [Claude Doc](https://claude.ai/artifact/3v3mhEUzAoTzygrChpAkWT).
Решения и их причины: [PROJECT.md](PROJECT.md). Правила для ИИ-агентов: [AGENTS.md](AGENTS.md).

## Статус

| Этап | Содержание | Статус |
|---|---|---|
| 1 | Каркас, конфиг, загрузка данных, проверки данных, тесты | **готов (v0.1)**, снимок: 600 событий, 30 тикеров |
| 2 | День 0, market model, AR/CAR, тесты значимости, эталон в Excel | **готов (v0.2)** |
| 3 | Характеристики отчёта (SEC XBRL), регрессия CAR, отчёт и карточки | **готов** (тег v0.3 — после слияния PR) |
| 4 | Placebo, устойчивость, регрессионные тесты, документация | — |

## Установка

Нужен Python 3.11 или новее.

```bash
git clone https://github.com/misobid0git/earnings-analyzer.git
cd earnings-analyzer
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest                   # все тесты работают без интернета
```

## Ключи и контакты (файл .env)

```bash
cp .env.example .env
```

В `.env` впишите:

* `ALPHAVANTAGE_API_KEY` — бесплатный ключ с https://www.alphavantage.co/support/#api-key.
  Лимит 25 запросов в день, один запрос = вся история одного тикера, поэтому
  30 тикеров скачиваются за 2 дня (повторный запуск продолжает с места остановки: уже
  скачанное лежит в кэше `data/raw/`). Без ключа консенсус EPS берётся из yfinance.
* `SEC_USER_AGENT` — SEC EDGAR требует в запросе имя и email, например
  `Ivan Ivanov ivan@example.com`.

`.env` в `.gitignore`: ключи никогда не попадают в git и не печатаются в лог.

## Запуск (этап 1)

```bash
python -m src.main check-av AAPL      # какие поля реально отдаёт Alpha Vantage EARNINGS
python -m src.main download           # скачать всё (кэш в data/raw/) → data/processed/*.csv
python -m src.main validate           # проверки данных → output/data_quality_report.csv
python -m src.main snapshot --note "первая загрузка"   # заморозить в data/snapshot/ (в git)
python -m src.main validate --source snapshot          # проверить снимок
```

`download --refresh` игнорирует кэш и скачивает заново. Лог каждого запуска — в `output/run.log`.

`snapshot` не создаёт снимок, если в данных есть ошибки уровня `error`: сначала
надо разобраться с ними (см. `output/data_quality_report.csv`).

## Запуск (этап 2): event study

```bash
python -m src.main event-study                       # со снимка data/snapshot/ (без интернета)
python -m src.main event-study --source processed    # со свежей загрузки data/processed/
```

Сначала прогоняются проверки данных (при ошибках расчёт останавливается), затем:

1. `events.py` — день 0 по времени отчёта (post-market → следующий торговый день),
   сверка времени с 8-K, исключения;
2. `metrics.py` — market model на окне [−250; −11] и market-adjusted, AR по дням [−5; +20],
   CAR по окнам [0; +1], [−1; +1], [−5; −2], [+2; +20];
3. `stats.py` — t-тест, тест знаков, Уилкоксон, BMP для среднего CAR.

Результат — в `output/`: `events.csv` (день 0, статус и причина исключения),
`estimation.csv` (α, β, σ), `abnormal_returns.csv`, `car.csv`, `car_tests.csv`.
Как устроены эталонные примеры — [docs/reference_example.md](docs/reference_example.md).

## Откуда данные

| Что | Основной источник | Резерв |
|---|---|---|
| Даты отчётов, EPS факт и консенсус | Alpha Vantage `EARNINGS` | yfinance `get_earnings_dates` |
| Время публикации (до/после торгов) | Alpha Vantage `reportTime`, если есть; иначе время приёма формы 8-K Item 2.02 в SEC | yfinance (время в дате отчёта) |
| Выручка, чистая прибыль, EPS (GAAP) | SEC EDGAR XBRL `companyfacts` | — |
| Цены (скорректированное закрытие) | yfinance | Stooq |
| Бенчмарк | SPY; отраслевые SPDR ETF (XLK, XLF, XLV, XLP, XLY, XLI, XLE) | — |

Выборка (30 компаний, 2021–2025) и окна заданы в [config.yaml](config.yaml).

## Структура

```
earnings-analyzer/
├── config.yaml          # тикеры, сектора, даты, окна, пороги проверок
├── requirements.txt     # версии зафиксированы
├── .env.example         # шаблон для ключей (.env — в .gitignore)
├── src/
│   ├── config.py        # чтение и проверка config.yaml, секреты из .env
│   ├── schemas.py       # контракты таблиц: колонки и типы
│   ├── data.py          # загрузка + кэш + парсеры (Alpha Vantage, yfinance, Stooq, SEC)
│   ├── validate.py      # проверки качества данных
│   ├── snapshot.py      # замороженный снимок с хешами SHA-256
│   ├── main.py          # командная строка
│   ├── events.py        # день 0, сверка времени с 8-K, исключения (этап 2)
│   ├── metrics.py       # market model, market-adjusted, AR, CAR (этап 2)
│   ├── stats.py         # t-тест, знаков, Уилкоксон, BMP (этап 2)
│   └── fundamentals.py, reporting.py   # этапы 3–4
├── tests/               # pytest; fixtures/ — синтетические ответы API и эталон в Excel
├── scripts/             # make_reference_xlsx.py — построить эталонную книгу Excel
├── docs/                # reference_example.md — эталоны, посчитанные вручную
├── data/
│   ├── raw/             # кэш API (не в git)
│   ├── processed/       # собранные таблицы (не в git)
│   └── snapshot/        # замороженный набор данных (в git)
└── output/              # отчёты и лог (не в git)
```

## Таблицы (контракты)

Колонки и типы каждой таблицы зафиксированы в [src/schemas.py](src/schemas.py):

* `earnings` — ticker, fiscal_date_ending, report_date, report_time
  (pre-market / intraday / post-market / unknown), report_time_source, eps_reported,
  eps_estimated, eps_surprise, eps_surprise_pct, source;
* `prices` — date, ticker, close, adj_close, volume, source;
* `fundamentals` — сырые факты XBRL: ticker, cik, concept (revenue / net_income /
  eps_diluted), tag, unit, start, end, val, fy, fp, form, filed, accn;
* `filings_8k` — формы 8-K с Item 2.02: ticker, cik, accession, filing_date,
  acceptance_datetime, items, report_time;
* `data_quality_report` — check, table, severity (error / warning / info), ticker, key, detail;
* `events` — event_id, ticker, fiscal_date_ending, report_date, report_time, report_time_source,
  time_check_8k (match / conflict / no_8k / unknown), day0, main_start, main_end, status, exclusion_reason;
* `estimation` — event_id, ticker, model, alpha, beta, sigma, n_obs, r2, est_first, est_last, mkt_mean, mkt_ss;
* `abnormal_returns` — event_id, ticker, model, rel_day, date, ret, mkt_ret, expected_ret, ar;
* `car` — event_id, ticker, model, window, start, end, car, car_sd, scar, n_days;
* `car_tests` — model, window, start, end, n, mean, median, sd, t_stat, p_t, share_pos, p_sign,
  p_wilcoxon, bmp_t, p_bmp.

## Тесты

```bash
python -m pytest
```

Тесты не ходят в сеть. Что проверяется на этапе 1:

* парсеры всех источников на синтетических ответах в формате API (`tests/fixtures/`);
* правило «до/во время/после торгов» на границах 09:30 и 16:00;
* кэш: повторный запуск не ходит в сеть, ответ «лимит исчерпан» не кэшируется;
* полная загрузка из готового кэша без сети;
* проверки данных: чистые данные проходят, а дубль события, цена ×100, перепутанные
  даты, отрицательная выручка, нет бенчмарка — ловятся;
* снимок: повреждение файла после снимка обнаруживается по хешу.

Этап 2:

* день 0: pre-market / intraday / post-market, пятница → понедельник, праздник 4 июля,
  отчёт в выходной, время неизвестно → окно [−1; +1];
* сверка времени с 8-K: расхождение → время 8-K и пометка `conflict`;
* синтетика из ТЗ 5.1: β = 1,5 ± 0,05, скачок +5% в день 0 → AR₀ ≈ 5%;
* ручной эталон (5 дней, ровные числа) и реальный эталон NVDA 28.08.2024 в Excel —
  совпадение до 10⁻¹⁰;
* тесты знаков, Уилкоксона и t-тест на примерах с ответом из таблиц;
* должны «упасть»: сдвинутый день 0, сдвиг рынка на день, повтор события или цены,
  неположительная цена, дыра в календаре бенчмарка; короткая история и пропуск цены
  в окне [−1; +20] исключают событие с причиной, а не заполняются.

## Запуск (этап 3): сюрприз, группы, регрессия, отчёт

```bash
python -m src.main report                 # со снимка: всё ниже за ~10 секунд
python -m src.main case NVDA 2024-08-28   # карточка одного события (сценарий демо)
```

`report` прогоняет event study этапа 2 и затем:

1. `fundamentals.py` — квартальные выручка и прибыль из SEC XBRL (первое раскрытие, Q4 = год − 3 квартала),
   рост г/г, изменение маржи, SURP = (EPS − консенсус) / P(−2) и запасной SUE;
2. `stats.py` — CAR по третям сюрприза и по beat/miss (t, знаки, Уилкоксон, BMP, разница групп),
   кривые среднего CAR с дня −5 по +20, регрессия CAR на сюрприз и рост с FE квартала
   и ошибками, кластеризованными по неделе отчёта;
3. `reporting.py` — `output/report.md`, `output/figures/car_by_group.png`, `output/figures/surp_vs_car.png`,
   карточки «прибыль выросла, цена упала» в `output/cases/`.

Таблицы: `features.csv`, `group_tests.csv`, `car_paths.csv`, `regression.csv`, `surprise_checks.csv`
(большие сюрпризы для ручной проверки). Повторный запуск со снимка даёт побайтно те же файлы.
