# Earnings Analyzer

Event study реакции акций США на квартальную отчётность: насколько цена реагирует
на неожиданную часть результата (сюрприз по EPS против консенсуса), а не на рост
прибыли как таковой. Курсовой проект «Программирование для финансистов» (ВШЭ).

Полное ТЗ: [Claude Doc](https://claude.ai/artifact/3v3mhEUzAoTzygrChpAkWT).
Решения и их причины: [PROJECT.md](PROJECT.md). Правила для ИИ-агентов: [AGENTS.md](AGENTS.md).

## Статус

| Этап | Содержание | Статус |
|---|---|---|
| 1 | Каркас, конфиг, загрузка данных, проверки данных, тесты | **готов (v0.1)**, реальные данные ещё не скачаны |
| 2 | День 0, market model, AR/CAR, тесты значимости, эталон в Excel | — |
| 3 | Характеристики отчёта (SEC XBRL), регрессия CAR, отчёт и карточки | — |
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
│   └── events.py, fundamentals.py, metrics.py, stats.py, reporting.py   # этапы 2–4
├── tests/               # pytest; fixtures/ — синтетические ответы API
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
* `data_quality_report` — check, table, severity (error / warning / info), ticker, key, detail.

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
