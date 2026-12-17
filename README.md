# Earnings Analyzer

[![tests](https://github.com/misobid0git/earnings-analyzer/actions/workflows/tests.yml/badge.svg)](https://github.com/misobid0git/earnings-analyzer/actions/workflows/tests.yml)

Event study реакции акций США на квартальную отчётность: насколько цена реагирует
на неожиданную часть результата (сюрприз по EPS против консенсуса), а не на рост
прибыли как таковой. Курсовой проект «Программирование для финансистов» (ВШЭ).

Полное ТЗ: [Claude Doc](https://claude.ai/artifact/3v3mhEUzAoTzygrChpAkWT).
Решения, альтернативы и ограничения: [PROJECT.md](PROJECT.md). Как использовали ИИ: [AI_LOG.md](AI_LOG.md).
Правила для ИИ-агентов: [AGENTS.md](AGENTS.md).

## Главное за минуту

30 компаний S&P 500 (6 секторов), 600 квартальных отчётов 2021–2025, market model на [−250; −11],
CAR в окне [0; +1]. Все числа — со снимка `data/snapshot/` командой `python -m src.main report`.

**Итоговый отчёт с графиками без запуска кода: [docs/results/report.md](docs/results/report.md)** (штамп версии кода и данных — в начале отчёта).

| Вопрос | Ответ | Число |
|---|---|---|
| RQ1. Связана ли реакция цены с сюрпризом? | да, в этой выборке | CAR верхней трети сюрприза +1,03%, нижней −1,27%, разница +2,30 п.п. (t = 4,57; с кластерами по компаниям t = 3,95) |
| RQ2. Сюрприз или рост прибыли? | сюрприз | b₁ = 3,62 (t = 3,91 по кластерам недель, 3,35 по компаниям, 3,18 по обоим); рост выручки и прибыли незначимы |
| RQ3. Добавляют ли маржа и выручка? | не обнаружено | R²: только сюрприз 0,074, всё вместе 0,078 |
| RQ4. Есть ли дрейф после отчёта? | не обнаружен | CAR [+2; +20] верхняя − нижняя +0,79 п.п., p = 0,23 |
| RQ5. «Прибыль выросла, цена упала» объясняется сюрпризом или маржой? | нет | только 7 из 49 случаев |
| Placebo на 3000 случайных датах | метод не находит эффект там, где его нет | средний CAR −0,07 п.п. (p = 0,09), «значимых» 5,1% |
| Перестановочный тест (1000 раз) | случайностью связь объяснить трудно | p = 0,001 для b₁ и для разницы третей (ни одна перестановка не дала столько же) |
| Устойчивость | вывод тот же в 16 из 16 вариантов с SURP | 3 модели × 2 окна, без винзоризации, подвыборки, кластеры по компаниям и двусторонние |
| Данные против пресс-релизов (20 случайных событий, SEC 8-K) | совпадают, кроме известной ошибки WMT | дата 19 из 19, время 17 из 17, EPS 18 из 20 (2 — WMT до сплита, консенсус уже исключён); проверял ИИ по первоисточнику, см. PROJECT.md |

Связь, а не причинность: прогноз компании (guidance) и консенсус по выручке в бесплатных данных
недоступны (см. «Ограничения» в PROJECT.md). Числа пересчитаны после замечаний рецензента
(декабрь 2026): исправлен масштаб EPS Honeywell, убран look-ahead в данных XBRL, добавлены
проверки базы EPS, сплитов и сопутствующих 8-K — см. раздел «Проверки по замечаниям рецензента»
в PROJECT.md. Вывод не изменился.

## Воспроизвести с нуля (без интернета и без ключей)

Нужен Python 3.11 или новее (проверено на 3.13). Всё считается со снимка данных, который лежит в git.

```bash
git clone https://github.com/misobid0git/earnings-analyzer.git
cd earnings-analyzer
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest                   # 280 тестов, ~1,5 минуты, без сети
python -m src.main report          # все таблицы, графики и отчёт, ~20 секунд
```

Результат — `output/report.md` (открывается в любом редакторе Markdown или на GitHub),
графики в `output/figures/`, карточки событий в `output/cases/`, таблицы в `output/*.csv`.
Повторный запуск даёт побайтно те же файлы: случайные числа (placebo, перестановки)
идут от фиксированного `robustness.seed` в `config.yaml`.

Ключевые числа зафиксированы в `tests/expected/headline.json`; `tests/test_headline.py` падает,
если код, конфиг или данные сдвинули результат. Проверить у себя: `python -m src.main headline`.

## Сценарий демо (защита)

```bash
python -m src.main report                 # весь расчёт: event study → сюрприз → группы → регрессия → проверки
python -m src.main case NVDA 2024-08-28   # карточка: EPS выше консенсуса, прибыль +168%, а CAR −7,7%
python -m src.main case ORCL 2025-12-10   # ещё один «парадокс»: CAR −14,2%
```

Эталон для ручной проверки: `tests/fixtures/reference_event/` — то же событие NVDA, посчитанное формулами
Excel ([docs/reference_example.md](docs/reference_example.md)).

## Все команды

| Команда | Что делает | Нужен интернет |
|---|---|---|
| `python -m src.main report` | event study, сюрприз и рост из XBRL, группы, регрессия, карточки, placebo, перестановки, устойчивость → `output/` | нет |
| `python -m src.main report --publish` | то же + копия итога (отчёт, графики, карточки, небольшие таблицы, штамп) в `docs/results/` для git; только со снимка и с чистого дерева git | нет |
| `python -m src.main report --skip-checks` | то же без этапа 4 (быстрее) | нет |
| `python -m src.main case TICKER ГГГГ-ММ-ДД` | карточка одного события | нет |
| `python -m src.main event-study` | только этап 2: день 0, AR/CAR, тесты значимости | нет |
| `python -m src.main headline [--write]` | ключевые числа; `--write` обновляет эталон регрессионных тестов | нет |
| `python -m src.main validate --source snapshot` | проверки качества данных снимка | нет |
| `python -m src.main download [--refresh]` | скачать данные заново (кэш в `data/raw/`) | да, ключи |
| `python -m src.main validate` | проверить скачанное (`data/processed/`) | нет |
| `python -m src.main snapshot --note "..."` | заморозить проверенные данные в `data/snapshot/` | нет |
| `python -m src.main check-av AAPL` | какие поля отдаёт Alpha Vantage EARNINGS | да, ключ |
| `python -m src.main manual-check make [--xlsx F]` | шаблон ручной сверки 20 случайных событий с пресс-релизами → `data/manual_check.csv`, с `--xlsx` ещё книга Excel по 5 событий на участника ([инструкция](docs/manual_check.md)) | нет |
| `python -m src.main manual-check report [--file F]` | сверить заполненный шаблон (.csv или .xlsx): дата, время, EPS, консенсус → `output/manual_check_result.csv` | нет |

Любую команду со снимка можно запустить на свежих данных: `--source processed`.

## Обновить данные (нужны ключи)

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

```bash
python -m src.main download                       # → data/processed/*.csv, лог в output/run.log
python -m src.main validate                       # → output/data_quality_report.csv
python -m src.main snapshot --note "что изменилось"
python -m src.main headline --write               # пересчитать эталон чисел; diff объяснить в PROJECT.md
python -m pytest
```

`snapshot` не создаёт снимок, если в данных есть ошибки уровня `error`.
Текущий снимок: консенсус для 25 тикеров из Alpha Vantage, для 5 тикеров энергетики (XOM, CVX, COP, SLB, EOG) —
из yfinance (в день первой загрузки кончился дневной лимит Alpha Vantage). Вариант «только Alpha Vantage»
есть в проверках устойчивости: вывод тот же.

## Откуда данные

| Что | Основной источник | Резерв |
|---|---|---|
| Даты отчётов, EPS факт и консенсус | Alpha Vantage `EARNINGS` | yfinance `get_earnings_dates` |
| Время публикации (до/после торгов) | Alpha Vantage `reportTime`, сверка со временем приёма формы 8-K Item 2.02 в SEC (при расхождении верим 8-K) | yfinance |
| Выручка, чистая прибыль (GAAP) | SEC EDGAR XBRL `companyfacts` | — |
| Цены (скорректированное закрытие) | yfinance | Stooq |
| Бенчмарк | SPY; отраслевые SPDR ETF (XLK, XLF, XLV, XLP, XLY, XLI, XLE) для проверки устойчивости | — |

Выборка (30 компаний, 2021–2025), окна, пороги и seed заданы в [config.yaml](config.yaml).

## Как устроен расчёт

```
download → validate → snapshot                     (этап 1: data.py, validate.py, snapshot.py)
   → events → metrics → stats                       (этап 2: день 0, AR/CAR, t / знаки / Уилкоксон / BMP)
   → fundamentals → stats → reporting               (этап 3: SURP, рост из XBRL, группы, регрессия, отчёт)
   → robustness → headline                          (этап 4: placebo, перестановки, устойчивость, эталон чисел)
```

1. `events.py` — день 0 по времени отчёта (post-market → следующий торговый день), сверка с 8-K, исключения.
2. `metrics.py` — market model (SPY) на [−250; −11], market-adjusted и market model с отраслевым ETF;
   AR по дням [−5; +20]; CAR по окнам [0; +1], [−1; +1], [−5; −2], [+2; +20].
3. `fundamentals.py` — квартальные выручка и прибыль из XBRL (первое раскрытие, point-in-time: q−4 только
   раскрытое до даты отчёта, q — из отчёта того же квартала; Q4 = год − 3 квартала),
   рост г/г, маржа, SURP = (EPS − консенсус) / P(−2), запасной SUE = (EPS − EPS год назад) / P(−2).
4. `stats.py` — тесты среднего CAR, трети сюрприза и beat/miss, кривые CAR, регрессия CAR с FE квартала
   и ошибками, кластеризованными по неделе отчёта (в проверках — по компании и двусторонне).
5. `eps_audit.py` — сверка EPS источника с GAAP EPS из XBRL: масштаб (Honeywell, сплиты), база GAAP / adjusted;
   скачки цены в дни сплитов и выделений → `output/eps_audit.csv`, `eps_audit_tickers.csv`, `price_actions.csv`.
6. `robustness.py` — placebo на случайных датах, перестановочный тест, сетка устойчивости.
7. `reporting.py` — `output/report.md` со штампом версии (`provenance.py`: коммит, хэши снимка и config.yaml;
   полностью — `output/run_manifest.json`), графики, карточки «прибыль выросла, цена упала».

## Структура

```
earnings-analyzer/
├── config.yaml          # тикеры, сектора, даты, окна, пороги, seed
├── requirements.txt     # версии зафиксированы
├── .env.example         # шаблон для ключей (.env — в .gitignore)
├── src/
│   ├── config.py        # чтение и проверка config.yaml, секреты из .env
│   ├── schemas.py       # контракты таблиц: колонки и типы
│   ├── data.py          # загрузка + кэш + парсеры (Alpha Vantage, yfinance, Stooq, SEC)
│   ├── validate.py      # проверки качества данных
│   ├── snapshot.py      # замороженный снимок с хешами SHA-256
│   ├── events.py        # день 0, сверка времени с 8-K, исключения
│   ├── metrics.py       # модели нормальной доходности, AR, CAR
│   ├── fundamentals.py  # кварталы из XBRL, рост, маржа, SURP / SUE
│   ├── eps_audit.py     # сверка EPS источника с XBRL, сплиты и выделения
│   ├── stats.py         # тесты значимости, группы, регрессия с кластерами (в т. ч. двусторонними)
│   ├── robustness.py    # placebo, перестановки, устойчивость
│   ├── headline.py      # ключевые числа для регрессионных тестов
│   ├── provenance.py    # штамп версии: коммит, хэши снимка и config.yaml
│   ├── reporting.py     # отчёт, графики, карточки
│   ├── manual_check.py  # ручная сверка событий с пресс-релизами (шаблон и проверка)
│   └── main.py          # командная строка
├── .github/workflows/   # tests.yml — автозапуск тестов на GitHub
├── tests/               # pytest; fixtures/ — синтетика в формате API и эталон в Excel; expected/ — эталон чисел
├── scripts/             # make_reference_xlsx.py — построить эталонную книгу Excel
├── docs/                # reference_example.md — эталоны; manual_check.md — инструкция сверки;
│                        # results/ — опубликованный итоговый отчёт (report --publish)
├── data/
│   ├── raw/             # кэш API (не в git)
│   ├── processed/       # собранные таблицы (не в git)
│   ├── snapshot/        # замороженный набор данных (в git)
│   └── manual_check.csv # ручная сверка 20 событий с пресс-релизами (в git, заполняет команда)
└── output/              # отчёты, графики и лог (не в git, пересоздаются командой report)
```

Колонки и типы каждой таблицы зафиксированы в [src/schemas.py](src/schemas.py).

## Тесты

```bash
python -m pytest
```

280 тестов, без сети. Они же запускаются автоматически на GitHub (GitHub Actions,
`.github/workflows/tests.yml`) на каждый push и pull request. Что проверяется:

* **Данные (этап 1):** парсеры всех источников на синтетике в формате API; правило «до/после торгов» на
  границах 09:30 и 16:00; кэш; проверки данных ловят дубль события, цену ×100, перепутанные даты,
  отрицательную выручку, нет бенчмарка; порча снимка ловится по хешу.
* **Event study (этап 2):** день 0 (пятница → понедельник, праздник, выходной); синтетика с известным
  ответом (β = 1,5, скачок +5% в день 0 → AR₀ ≈ 5%); ручной эталон и эталон NVDA в Excel совпадают
  до 10⁻¹⁰; должны «упасть»: сдвинутый день 0, повтор цены, дыра в календаре бенчмарка.
* **Анализ (этап 3):** кварталы XBRL сверены с пресс-релизами AAPL и NVDA; регрессия с кластерами
  сверена со statsmodels до 10⁻⁸; группы, карточки, «парадоксы».
* **Проверки метода (этап 4):** отраслевая модель с ETF = SPY совпадает с market model; placebo-даты
  не ближе 20 торговых дней к отчётам и воспроизводятся по seed; перестановочный тест даёт минимальный
  p при сильной связи и большой p без связи; **регрессионные тесты**: ключевые числа на снимке совпадают
  с `tests/expected/headline.json`, а сам файл — с текущими снимком и `config.yaml` (хэши).
* **Замечания рецензента (`tests/test_review_fixes.py`):** EPS Honeywell совпадает с пресс-релизом
  (2,82, а не 5,64 из Alpha Vantage); у всех 30 компаний EPS источника в масштабе GAAP EPS из XBRL с учётом
  сплитов, а без поправки проверка обязана найти Honeywell; в дни сплитов NVDA, WMT и выделений MRK, HON
  нет скачка цены; цифры q−4 раскрыты до даты отчёта, цифры квартала — в отчёте того же квартала
  (нет look-ahead); двусторонняя кластеризация; поиск сопутствующих 8-K; штамп версии.

## Ограничения

Кратко: связь, а не причинность; консенсус только по EPS (не по выручке и не прогноз компании);
консенсус Alpha Vantage — non-GAAP, XBRL — GAAP; ошибка выжившего (30 крупных компаний, доживших
до конца периода); дневные данные. Полный список с тем, что с каждым ограничением сделано, — в
[PROJECT.md](PROJECT.md#ограничения).
