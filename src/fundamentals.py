"""Квартальные выручка и прибыль из фактов XBRL, рост г/г, маржа, SURP, SUE (этап 3).

Вход — таблица fundamentals (сырые факты, см. schemas.py) и earnings.
Правила (ТЗ 3.1): тег выручки — первый из XBRL_CONCEPTS['revenue'], который есть у
компании; Q4 = год − (Q1+Q2+Q3); берётся первое раскрытие по дате filed.
"""


def build_features(*args, **kwargs):  # pragma: no cover - этап 3
    raise NotImplementedError("Этап 3: fundamentals.build_features")
