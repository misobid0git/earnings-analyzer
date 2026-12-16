"""Таблица событий и день 0 (этап 2).

Контракт выхода — events.csv: ticker, event_id, report_date, report_time, day0.
Правило дня 0 (ТЗ 2.1): pre-market/intraday → дата отчёта; post-market → следующий
торговый день; unknown → дата отчёта, основное окно [-1; +1].
"""


def build_events(*args, **kwargs):  # pragma: no cover - этап 2
    raise NotImplementedError("Этап 2: events.build_events")
