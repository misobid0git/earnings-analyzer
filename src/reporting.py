"""Отчёт этапа 3: таблицы, графики CAR по группам, карточки кейсов (ТЗ 4.3, RQ1–RQ5).

* `analysis_table` — одна строка на событие: характеристики отчёта + CAR основной модели;
* `explain` — короткое объяснение по правилам из чисел (без языковой модели, проверяется тестом);
* `case_card` — карточка события в Markdown;
* `plot_car_by_group`, `plot_surp_vs_car` — графики в output/figures/;
* `build_report` — output/report.md;
* этап 4: `plot_placebo`, `plot_permutation`, `robustness_md` — проверки метода в отчёте.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .robustness import ALPHA as ALPHA_REPORT

log = logging.getLogger(__name__)

GROUP_NAMES = {"low": "хуже ожиданий (нижняя треть)", "mid": "в рамках (средняя треть)",
               "high": "лучше ожиданий (верхняя треть)", "high_minus_low": "верхняя − нижняя",
               "beat": "EPS выше консенсуса", "meet": "EPS = консенсус", "miss": "EPS ниже консенсуса",
               "beat_minus_miss": "beat − miss"}
WINDOW_NAMES = {"main": "[0; +1]", "event_main": "[0; +1]", "event_wide": "[−1; +1]",
                "pre_event": "[−5; −2]", "drift": "[+2; +20]", "run_up": "[−10; −1]", "long": "[−10; +20]"}


# --------------------------------------------------------------------------- таблица событий


def analysis_table(features: pd.DataFrame, events: pd.DataFrame, car: pd.DataFrame,
                   ar: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Характеристики + CAR основной модели по окнам + доходность акции и рынка в основном окне.

    Только события со status == ok. Колонки car_<окно>, ret_main, mkt_main, cluster, quarter.
    """
    model = cfg.analysis["model"]
    ok = events.loc[events["status"] == "ok", ["event_id", "report_time", "main_start", "main_end"]]
    c = car[car["model"] == model].pivot(index="event_id", columns="window", values="car")
    c.columns = [f"car_{w}" for w in c.columns]
    d = features.merge(ok, on="event_id", how="inner").merge(c, left_on="event_id", right_index=True, how="left")
    a = ar[ar["model"] == model].merge(ok[["event_id", "main_start", "main_end"]], on="event_id")
    a = a[(a["rel_day"] >= a["main_start"]) & (a["rel_day"] <= a["main_end"])]
    comp = a.groupby("event_id").agg(
        ret_main=("ret", lambda s: float(np.prod(1 + s) - 1)),
        mkt_main=("mkt_ret", lambda s: float(np.prod(1 + s) - 1)),
        expected_main=("expected_ret", "sum"))
    d = d.merge(comp, left_on="event_id", right_index=True, how="left")
    d["car"] = d["car_main"]
    d["cluster"] = d["report_date"].dt.to_period("W-SUN").astype(str)   # неделя пн–вс
    d["quarter"] = d["report_date"].dt.to_period("Q").astype(str)
    return d.sort_values(["ticker", "report_date"]).reset_index(drop=True)


def group_table(table: pd.DataFrame, n_groups: int) -> pd.DataFrame:
    """Длинная таблица групп: event_id, grouping, group."""
    from .stats import surprise_groups

    terc = surprise_groups(table["surprise"], n_groups)
    g1 = pd.DataFrame({"event_id": table["event_id"], "grouping": "surprise_tercile", "group": terc})
    g2 = pd.DataFrame({"event_id": table["event_id"], "grouping": "beat_miss", "group": table["beat_miss"]})
    g2 = g2[g2["group"].isin(["beat", "meet", "miss"])]
    return pd.concat([g1.dropna(subset=["group"]), g2], ignore_index=True)


def paradox_events(table: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """«Парадоксальные» события (RQ5): прибыль выросла > порога г/г, а CAR основного окна < порога."""
    a = cfg.analysis
    m = (table["ni_growth"] > float(a["paradox_min_ni_growth"])) & (table["car"] < float(a["paradox_max_car"]))
    return table[m].sort_values("car").reset_index(drop=True)


def rq5_share(paradox: pd.DataFrame) -> dict:
    """Доля «парадоксов», где есть негативный сюрприз или падение маржи (гипотеза RQ5)."""
    n = len(paradox)
    neg = paradox["surprise"] < 0
    mdown = paradox["margin_change"] < 0
    return {"n": n, "neg_surprise": int(neg.sum()), "margin_down": int(mdown.sum()),
            "either": int((neg | mdown).sum()), "share_either": float((neg | mdown).mean()) if n else np.nan}


# --------------------------------------------------------------------------- объяснение по правилам


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:+.{digits}f}%".replace("-", "−")


def _pp(x: float) -> str:
    return f"{100 * x:+.1f} п.п.".replace("-", "−")


def explain(r) -> list[str]:
    """Объяснение реакции по правилам из чисел. r — строка analysis_table (dict или Series).

    Факты: рост прибыли и выручки, EPS против консенсуса, маржа, рынок и аномальная часть.
    Вывод: что из чисел согласуется с направлением CAR; если ничего — честно сказать, что
    модель реакцию не объясняет (прогноз компании, другие новости).
    """
    g = r.get
    facts = []
    if pd.notna(g("ni_growth")):
        facts.append(f"прибыль {_pct(g('ni_growth'), 0)} г/г")
    elif g("ni_growth_flag") == "small_base":
        facts.append("рост прибыли не определён (база около нуля)")
    if pd.notna(g("rev_growth")):
        facts.append(f"выручка {_pct(g('rev_growth'), 0)} г/г")
    if g("surprise_source") == "consensus":
        d = g("eps_reported") - g("eps_estimated")
        if d > 0:
            facts.append(f"EPS выше консенсуса на {abs(g('eps_surprise_pct')):.1f}%")
        elif d < 0:
            facts.append(f"EPS ниже консенсуса на {abs(g('eps_surprise_pct')):.1f}%")
        else:
            facts.append("EPS совпал с консенсусом")
    elif g("surprise_source") == "sue":
        facts.append(f"консенсуса нет, SUE {_pct(g('sue'), 2)} цены")
    if pd.notna(g("margin_change")):
        facts.append(f"маржа {_pp(g('margin_change'))}")
    lines = [", ".join(facts)] if facts else []

    car = g("car")
    if pd.isna(car):
        return lines + ["CAR не посчитан"]
    if pd.notna(g("mkt_main")) and pd.notna(g("ret_main")):
        lines.append(f"акция {_pct(g('ret_main'))}, рынок {_pct(g('mkt_main'))}, аномальная часть (CAR) {_pct(car)}")

    sign = np.sign(car)
    why = []
    s = g("surprise")
    if pd.notna(s) and np.sign(s) == sign and s != 0:
        why.append("сюрприз по EPS того же знака")
    m = g("margin_change")
    if pd.notna(m) and np.sign(m) == sign and m != 0:
        why.append("маржа изменилась в ту же сторону")
    ng = g("ni_growth")
    if pd.notna(ng) and np.sign(ng) == sign and ng != 0:
        why.append("прибыль изменилась в ту же сторону")
    direction = "рост" if car > 0 else "падение"
    if why:
        lines.append(f"{direction.capitalize()} согласуется с данными: " + "; ".join(why) + ".")
    else:
        lines.append(f"Числа отчёта {direction} не объясняют: вероятно, прогноз компании (guidance) "
                     "или другие новости — модель их не видит.")
    return lines


# --------------------------------------------------------------------------- карточка


def _fmt_money(x: float) -> str:
    if pd.isna(x):
        return "—"
    return f"{x / 1e9:,.2f} млрд $".replace(",", " ")


def _fmt(x: float, f: str = "{:.2f}") -> str:
    return "—" if pd.isna(x) else f.format(x).replace("-", "−")


def case_card(r, ar_event: pd.DataFrame, note: str = "") -> str:
    """Карточка события в Markdown (ТЗ 4.3). ar_event — AR этого события основной модели."""
    g = r.get
    lines = [f"# {g('ticker')}: отчёт {g('report_date'):%Y-%m-%d} ({g('report_time')})", ""]
    lines += [f"День 0: {g('day0'):%Y-%m-%d}; основное окно [{g('main_start')}; +{g('main_end')}]; "
              f"квартал до {g('period_end'):%Y-%m-%d}." if pd.notna(g("period_end")) else
              f"День 0: {g('day0'):%Y-%m-%d}.", ""]
    lines += ["## Коротко", ""] + [f"* {x}" for x in explain(r)]
    if note:
        lines += [f"* Пометка: {note}"]
    lines += ["", "## Отчёт", "", "| Показатель | Квартал | Год назад | Изменение |", "|---|---|---|---|",
              f"| Выручка ({g('rev_tag') or '—'}) | {_fmt_money(g('rev'))} | {_fmt_money(g('rev_prev'))} | "
              f"{_fmt(g('rev_growth'), '{:+.1%}')} |",
              f"| Чистая прибыль ({g('ni_tag') or '—'}) | {_fmt_money(g('ni'))} | {_fmt_money(g('ni_prev'))} | "
              f"{_fmt(g('ni_growth'), '{:+.1%}')} |",
              f"| Маржа (NI / выручка) | {_fmt(g('margin'), '{:.1%}')} | {_fmt(g('margin_prev'), '{:.1%}')} | "
              f"{_fmt(100 * g('margin_change') if pd.notna(g('margin_change')) else np.nan, '{:+.1f} п.п.')} |",
              f"| EPS | {_fmt(g('eps_reported'))} | {_fmt(g('eps_prev_year'))} | |",
              "", "| Сюрприз | Значение |", "|---|---|",
              f"| Консенсус EPS | {_fmt(g('eps_estimated'))} |",
              f"| surprisePercentage источника | {_fmt(g('eps_surprise_pct'), '{:+.1f}%')} |",
              f"| SURP = (EPS − консенсус) / P(−2) | {_fmt(g('surp'), '{:+.3%}')} |",
              f"| SUE (сезонное случайное блуждание) | {_fmt(g('sue'), '{:+.3%}')} |",
              f"| Цена P(−2) | {_fmt(g('price_m2'))} |",
              f"| Мера в анализе | {g('surprise_source')} |"]
    if g("consensus_excluded"):
        lines += [f"| Консенсус исключён | {g('consensus_excluded')} |"]
    lines += ["", "## Реакция цены (market model)", "",
              "| Окно | CAR |", "|---|---|"]
    for w in ("run_up", "pre_event", "main", "event_wide", "drift", "long"):
        if f"car_{w}" not in r:   # широкие окна необязательны (config.yaml)
            continue
        lines.append(f"| {w} {WINDOW_NAMES[w]} | {_fmt(g(f'car_{w}'), '{:+.2%}')} |")
    if len(ar_event):
        lines += ["", "| День | Дата | Акция | Рынок | Ожидаемая | AR |", "|---|---|---|---|---|---|"]
        for a in ar_event[ar_event["rel_day"].between(-2, 5)].itertuples(index=False):
            lines.append(f"| {a.rel_day:+d} | {a.date:%Y-%m-%d} | {_fmt(a.ret, '{:+.2%}')} | "
                         f"{_fmt(a.mkt_ret, '{:+.2%}')} | {_fmt(a.expected_ret, '{:+.2%}')} | {_fmt(a.ar, '{:+.2%}')} |")
    lines += ["", "Объяснение строится правилами из чисел (reporting.explain). Модель видит только EPS, "
              "выручку и прибыль: прогноз компании, выручку против консенсуса и другие новости она не видит.", ""]
    return "\n".join(lines)


def write_cases(table: pd.DataFrame, ar: pd.DataFrame, event_ids, out_dir: Path, cfg: Config) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    notes = cfg.analysis.get("case_notes") or {}
    model = cfg.analysis["model"]
    paths = []
    for eid in event_ids:
        r = table[table["event_id"] == eid]
        if r.empty:
            raise KeyError(f"Событие {eid} не найдено среди событий в расчёте")
        r = r.iloc[0]
        a = ar[(ar["event_id"] == eid) & (ar["model"] == model)]
        p = out_dir / f"{eid}.md"
        p.write_text(case_card(r, a, notes.get(eid, "")), encoding="utf-8")
        paths.append(p)
    return paths


# --------------------------------------------------------------------------- графики


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


COLORS = {"low": "#c0392b", "mid": "#7f8c8d", "high": "#1f77b4"}


def plot_car_by_group(paths: pd.DataFrame, model: str, out: Path) -> Path:
    """Средний CAR по дням для трёх групп сюрприза с 95% интервалом."""
    plt = _plt()
    p = paths[(paths["grouping"] == "surprise_tercile") & (paths["model"] == model)]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for grp in ("high", "mid", "low"):
        g = p[p["group"] == grp].sort_values("rel_day")
        if g.empty:
            continue
        x, y, se = g["rel_day"], 100 * g["mean_car"], 100 * g["se"]
        ax.plot(x, y, marker="o", ms=3, color=COLORS[grp], label=f"{GROUP_NAMES[grp]}, N = {int(g['n'].iloc[0])}")
        ax.fill_between(x, y - 1.96 * se, y + 1.96 * se, color=COLORS[grp], alpha=0.12, lw=0)
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(-0.5, color="black", lw=0.8, ls=":")
    ax.set_xlabel("Торговый день относительно дня 0")
    first = int(p["rel_day"].min()) if len(p) else 0
    ax.set_ylabel(f"Средний CAR с дня {first:+d}, %".replace("-", "−"))
    ax.set_title("Средний CAR по третям сюрприза EPS (market model, 95% ДИ)")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, metadata={"Software": None})
    plt.close(fig)
    return out


def plot_surp_vs_car(table: pd.DataFrame, groups: pd.DataFrame, out: Path, winsor: tuple[float, float]) -> Path:
    """Точечный график: сюрприз (% цены) против CAR[0;+1]; оси обрезаны по перцентилям винзоризации."""
    from .stats import winsorize

    plt = _plt()
    d = table.dropna(subset=["surprise", "car"]).merge(
        groups[groups["grouping"] == "surprise_tercile"][["event_id", "group"]], on="event_id", how="left")
    x = 100 * winsorize(d["surprise"].to_numpy(), *winsor)
    y = 100 * winsorize(d["car"].to_numpy(), *winsor)
    fig, ax = plt.subplots(figsize=(7, 5))
    for grp in ("low", "mid", "high"):
        m = (d["group"] == grp).to_numpy()
        ax.scatter(x[m], y[m], s=14, alpha=0.6, color=COLORS[grp], label=GROUP_NAMES[grp])
    if len(d) >= 3 and np.ptp(x) > 0:
        b, a = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, a + b * xs, color="black", lw=1.2, label=f"МНК: CAR = {a:.2f} + {b:.2f}·SURP")
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("Сюрприз EPS, % цены (винзоризовано 1/99%)")
    ax.set_ylabel("CAR основного окна, % (винзоризовано 1/99%)")
    ax.set_title(f"Сюрприз против реакции цены, N = {len(d)}")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, metadata={"Software": None})
    plt.close(fig)
    return out



MODEL_NAMES = {"market_model": "market model (SPY)", "market_adjusted": "market-adjusted (R − R_SPY)",
               "sector_model": "market model (отраслевой ETF)"}


def plot_placebo(placebo_car: pd.DataFrame, placebo_events: pd.DataFrame, car: pd.DataFrame,
                 events: pd.DataFrame, model: str, out: Path) -> Path:
    """Распределение CAR основного окна: настоящие отчёты против placebo-дат (плотности, %)."""
    plt = _plt()

    def main_car(c, e):
        ok = set(e.loc[e["status"] == "ok", "event_id"])
        x = c[(c["model"] == model) & (c["window"] == "main") & c["event_id"].isin(ok)]["car"].dropna()
        return 100 * x.to_numpy()

    real, pl = main_car(car, events), main_car(placebo_car, placebo_events)
    lim = float(np.quantile(np.abs(np.concatenate([real, pl])), 0.99))
    bins = np.linspace(-lim, lim, 61)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(pl, bins=bins, density=True, alpha=0.55, color="#7f8c8d", label=f"placebo-даты, N = {len(pl)}")
    ax.hist(real, bins=bins, density=True, alpha=0.55, color="#1f77b4", label=f"дни отчётов, N = {len(real)}")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("CAR [0; +1], % (обрезано по 99-му перцентилю |CAR|)")
    ax.set_ylabel("Плотность")
    ax.set_title(f"Отчёты против случайных дат ({MODEL_NAMES.get(model, model)})")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, metadata={"Software": None})
    plt.close(fig)
    return out


BOOT_NAMES = {"mean_car": "средний CAR [0; +1], п.п.", "high_minus_low": "разница «верхняя − нижняя треть», п.п.",
              "b1_full": "b₁ полной регрессии"}
SCHEME_NAMES = {"event": "события", "firm": "компании целиком"}


def plot_bootstrap(draws: dict, summary: pd.DataFrame, out: Path) -> Path:
    """Бутстрап-распределения трёх чисел (две схемы), реальное значение, 95% ДИ и ноль."""
    plt = _plt()
    stats_ = [s for s in BOOT_NAMES if any(k[0] == s for k in draws)]
    fig, axes = plt.subplots(1, len(stats_), figsize=(4.2 * len(stats_), 4.6), squeeze=False)
    colors = {"event": "#1f77b4", "firm": "#e67e22"}
    for ax, stat in zip(axes[0], stats_):
        scale = 1.0 if stat == "b1_full" else 100.0
        for scheme in ("event", "firm"):
            x = draws.get((stat, scheme))
            if x is None or not len(x):
                continue
            r = summary[(summary["statistic"] == stat) & (summary["scheme"] == scheme)].iloc[0]
            ax.hist(scale * x, bins=50, density=True, alpha=0.45, color=colors[scheme],
                    label=f"{SCHEME_NAMES[scheme]}: 95% ДИ [{scale * r.ci_low:.2f}; {scale * r.ci_high:.2f}]")
        real = summary.loc[summary["statistic"] == stat, "real"].iloc[0]
        ax.axvline(scale * real, color="black", lw=1.5, label=f"реальное {scale * real:.2f}")
        ax.axvline(0, color="#c0392b", lw=1, ls="--", label="0")
        ax.set_title(BOOT_NAMES[stat], fontsize=10)
        ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1)
        ax.grid(alpha=0.3)
    fig.suptitle("Бутстрап: повторные выборки с возвращением", fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, metadata={"Software": None})
    plt.close(fig)
    return out


def plot_permutation(perm_b1: np.ndarray, b1_real: float, p_value: float, out: Path) -> Path:
    """Гистограмма b₁ при перемешанном сюрпризе и реальный b₁."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ok = perm_b1[~np.isnan(perm_b1)]
    if len(ok) and not np.isnan(b1_real):
        ax.hist(ok, bins=40, color="#7f8c8d", alpha=0.8, label=f"b₁ при перемешанном сюрпризе, {len(ok)} раз")
        ax.axvline(b1_real, color="#c0392b", lw=2, label=f"реальный b₁ = {b1_real:.2f} (p = {p_value:.3f})")
        ax.legend(frameon=False, fontsize=9)
    else:
        ax.text(0.5, 0.5, "Регрессия не посчитана: мало событий", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("b₁ (полная регрессия CAR[0; +1])")
    ax.set_ylabel("Число перестановок")
    ax.set_title("Перестановочный тест: b₁ в данных против b₁ при случайном сюрпризе")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, metadata={"Software": None})
    plt.close(fig)
    return out


VARIANT_NAMES = {
    "base": "основной расчёт",
    "no_winsor": "без винзоризации регрессии",
    "sue": "SUE (EPS против EPS год назад) вместо SURP",
}


def _variant_name(r) -> str:
    from .robustness import SAMPLE_NAMES

    from .robustness import CLUSTER_NAMES

    if r.variant in VARIANT_NAMES:
        return VARIANT_NAMES[r.variant]
    if getattr(r, "cluster", "week") not in ("week", "", None) and not pd.isna(getattr(r, "cluster", "week")):
        return f"ошибки кластеризованы: {CLUSTER_NAMES[r.cluster]}"
    if r.sample != "all":
        return SAMPLE_NAMES[r.sample]
    return f"{MODEL_NAMES[r.model]}, окно {WINDOW_NAMES[r.window]}"


def placebo_md(pl: pd.DataFrame) -> str:
    rows = []
    for r in pl.itertuples(index=False):
        rows.append({"выборка": "placebo-даты" if r.sample == "placebo" else "дни отчётов",
                     "модель": MODEL_NAMES.get(r.model, r.model), "N": r.n, "ср. CAR, %": f"{100 * r.mean:+.3f}",
                     "t": f"{r.t_stat:.2f}", "p(t)": _p(r.p_t), "доля |SCAR| > 1,96": f"{100 * r.share_sig:.1f}%",
                     "ср. |CAR|, %": f"{100 * r.mean_abs:.2f}"})
    return _md_table(pd.DataFrame(rows))


def permutation_md(perm: pd.DataFrame) -> str:
    names = {"b1_full": "b₁ (полная регрессия)", "high_minus_low": "CAR верхняя − нижняя треть"}
    rows = []
    for r in perm.itertuples(index=False):
        f = (lambda x: f"{x:.3f}") if r.statistic == "b1_full" else (lambda x: f"{100 * x:+.2f} п.п.")
        rows.append({"статистика": names.get(r.statistic, r.statistic), "реальное": f(r.real),
                     "перестановки: 2,5% … 97,5%": f"{f(r.perm_q025)} … {f(r.perm_q975)}",
                     "|стат.| ≥ реального": f"{r.n_extreme} из {r.n_perm}", "p": f"{r.p_value:.4f}"})
    return _md_table(pd.DataFrame(rows))


def robustness_md(rob: pd.DataFrame) -> str:
    rows = []
    for r in rob.itertuples(index=False):
        rows.append({"вариант": _variant_name(r), "N": r.n_events,
                     "верхняя, %": f"{100 * r.mean_high:+.2f}", "нижняя, %": f"{100 * r.mean_low:+.2f}",
                     "разница, п.п.": f"{100 * r.diff:+.2f}", "t": f"{r.t_diff:.2f}",
                     "b₁": f"{r.b1:.2f}", "t(b₁)": f"{r.t_b1:.2f}", "N рег.": r.n_reg,
                     "вывод тот же": "да" if r.robust else "**нет**"})
    return _md_table(pd.DataFrame(rows))


def stage4_md(rob: dict, cfg: Config) -> list[str]:
    """Раздел отчёта «Проверки метода» (этап 4)."""
    model = cfg.analysis["model"]
    pl = rob["placebo"]
    p0 = pl[(pl["sample"] == "placebo") & (pl["model"] == model)].iloc[0]
    r = cfg.robustness
    grid = rob["robustness"]
    res_table = rob["table"]
    perm = rob["permutation"].set_index("statistic")
    b1, df = perm.loc["b1_full"], perm.loc["high_minus_low"]
    e0 = pl[(pl["sample"] == "events") & (pl["model"] == model)]
    ratio = float(e0["share_sig"].iloc[0] / p0["share_sig"]) if len(e0) and p0["share_sig"] > 0 else np.nan
    return [
        "## Проверки метода (этап 4)", "",
        "### Placebo: случайные даты без отчётов", "",
        f"Для каждой компании выбрано {r['placebo_draws_per_event']} случайных торговых дней на одно её событие "
        f"(не ближе {r['placebo_min_distance']} торговых дней к любому дню 0, seed {r['seed']}); CAR считается тем же "
        "кодом, что для отчётов. Если метод исправен, средний CAR ≈ 0, а доля «значимых» событий ≈ 5%.", "",
        placebo_md(pl), "",
        f"Критерий ТЗ 7 (основная модель: средний CAR placebo незначим на 5% и по модулю < "
        f"{100 * float(r['placebo_max_abs_mean']):.1f} п.п.): **{'выполнен' if rob['placebo_passed'] else 'НЕ выполнен'}** "
        f"(средний {100 * p0['mean']:+.3f} п.п., p = {_p(p0['p_t'])}). В дни отчётов доля «значимых» событий "
        f"в {ratio:.1f} раза больше, чем в случайные дни. Это согласуется с тем, что реакция связана именно с отчётами, "
        "а не с ошибкой модели нормальной доходности (но не доказывает, что её вызвал сам сюрприз).", "",
        "![Placebo](figures/placebo_vs_events.png)", "",
        "### Перестановочный тест", "",
        f"Сюрприз {int(r['permutations'])} раз случайно переставлялся между событиями; всё остальное (CAR, FE квартала, "
        "показатели роста) оставалось на месте. p = (1 + число перестановок с |стат.| ≥ |реальной|) / (1 + число перестановок).", "",
        permutation_md(rob["permutation"]), "",
        f"Разница третей не меньше реальной по модулю — в {int(df['n_extreme'])} из {int(df['n_perm'])} перестановок, "
        f"b₁ — в {int(b1['n_extreme'])}. Этот тест не опирается на нормальность CAR, которую предполагает t-тест.", "",
        "![Перестановки](figures/permutation_b1.png)", "",
        *bootstrap_md(rob.get("bootstrap"), r),
        *excess_md(rob.get("excess_surprise"), cfg),
        "### Устойчивость", "",
        "Разница CAR «верхняя − нижняя треть сюрприза» (t Уэлча) и b₁ полной регрессии (t по кластерам недель) "
        "в вариантах расчёта; в вариантах «ошибки кластеризованы» t обоих чисел — по кластерам компаний "
        "(или компаний и недель сразу). «Вывод тот же» — знак и значимость на 5% обоих чисел совпадают "
        "с основным расчётом. Совпадение во всех вариантах означает устойчивость к этим конкретным "
        "изменениям, а не к любым: выборка — 30 крупных компаний США за 2021–2025 гг.", "",
        robustness_md(grid), "",
        robust_text(grid, int((res_table["surprise_source"] == "sue").sum())), ""]


def bootstrap_md(b: pd.DataFrame | None, r: dict) -> list[str]:
    """Подраздел «Бутстрап» (замечание преподавателя: placebo в финансах редок, нужна ещё проверка)."""
    if b is None or b.empty:
        return []
    rows = []
    for x in b.itertuples(index=False):
        k = 1.0 if x.statistic == "b1_full" else 100.0
        rows.append({"число": BOOT_NAMES[x.statistic], "схема": SCHEME_NAMES[x.scheme],
                     "реальное": f"{k * x.real:+.2f}", "бутстрап-ошибка": f"{k * x.boot_se:.2f}",
                     "95% ДИ": f"[{k * x.ci_low:+.2f}; {k * x.ci_high:+.2f}]", "p": _p(x.p_value),
                     "0 вне ДИ": "да" if x.significant else "нет"})
    main = b[b["statistic"].isin(["high_minus_low", "b1_full"])]
    ok = bool(main["significant"].all())
    mc = b[b["statistic"] == "mean_car"]
    return ["### Бутстрап", "",
            f"События выбираются с возвращением {int(r['bootstrap_draws'])} раз (seed {r['bootstrap_seed']}), "
            "в каждой выборке числа считаются заново; 95% ДИ — 2,5% и 97,5% перцентили. Схема «компании целиком» "
            "берёт с возвращением 30 компаний со всеми их отчётами: отчёты одной компании похожи, и такой "
            "интервал шире и честнее. Бутстрап не предполагает нормальность CAR и — в отличие от перестановок — "
            "даёт интервал для самого эффекта, а не только p.", "",
            _md_table(pd.DataFrame(rows)), "",
            ("Разница третей и b₁ значимы в обеих схемах: 0 вне 95% ДИ, в том числе при выборке компаний целиком."
             if ok else "Не во всех схемах 0 вне 95% ДИ для разницы третей и b₁ — см. таблицу.")
            + ("" if mc["significant"].any() else
               " Средний CAR всех событий по-прежнему неотличим от нуля: эффект — в разнице между третями."), "",
            "![Бутстрап](figures/bootstrap.png)", ""]


def excess_md(x: pd.DataFrame | None, cfg: Config) -> list[str]:
    """Подраздел «Сюрприз сверх обычного для компании»."""
    if x is None or x.empty:
        return []
    e = cfg.surprise["excess"]
    g = x.set_index(["analysis", "spec", "term"])

    def row(name, key, k=1.0, unit=""):
        r = g.loc[key]
        return {"число": name, "значение": f"{k * r.coef:+.2f}{unit}",
                "t": "—" if pd.isna(r.t_stat) else f"{r.t_stat:.2f}", "p": _p(r.p_value),
                "95% ДИ (компании)": f"[{k * r.ci_low:+.2f}; {k * r.ci_high:+.2f}]",
                "R²": "—" if pd.isna(r.r2) else f"{r.r2:.3f}"}

    rows = [row("трети по SURP: верхняя − нижняя, п.п.", ("terciles", "surp", "high_minus_low"), 100),
            row("трети по «сверх обычного»: верхняя − нижняя, п.п.", ("terciles", "surp_excess", "high_minus_low"), 100),
            row("регрессия на SURP: b", ("regression", "surp", "surp")),
            row("регрессия на «сверх обычного»: b", ("regression", "excess", "surp_excess")),
            row("разложение: b при обычном запасе", ("regression", "decomposition", "surp_typical")),
            row("разложение: b при «сверх обычного»", ("regression", "decomposition", "surp_excess")),
            row("разница двух b разложения", ("regression", "decomposition", "excess_minus_typical"))]
    d = g.loc[("regression", "decomposition", "excess_minus_typical")]
    r2s, r2e = g.loc[("regression", "surp", "surp"), "r2"], g.loc[("regression", "excess", "surp_excess"), "r2"]
    same = d.p_value >= ALPHA_REPORT and r2e < r2s
    return ["### Сюрприз сверх обычного для компании", "",
            "Компании превышают консенсус в большинстве отчётов, у каждой свой обычный запас. Проверяем, реагирует "
            "ли рынок только на превышение сверх обычного: обычный запас = средний SURP компании за последние "
            f"{e['max_prior']} прошлых отчётов (не меньше {e['min_prior']}; только то, что было известно до отчёта), "
            "«сверх обычного» = SURP − обычный запас. Одна выборка для всех строк: "
            f"{int(g.loc[('regression', 'surp', 'surp'), 'n'])} событий (первые отчёты каждой компании выпадают). "
            "Регрессии — с FE квартала и кластерами по неделе; ДИ — бутстрап компаний целиком.", "",
            _md_table(pd.DataFrame(rows)), "",
            (f"Гипотеза не подтвердилась: «сверх обычного» объясняет реакцию хуже полного SURP (R² {r2e:.3f} против "
             f"{r2s:.3f}), а в разложении рынок реагирует и на обычный запас, и на остаток, с близкими коэффициентами "
             f"(разница {d.coef:+.2f}, p = {_p(d.p_value)}). Рынок не «вычитает» привычный запас компании; "
             "оговорка: обычный запас оценён по 4–8 кварталам, с шумом, что занижает его коэффициент."
             if same else
             f"R² «сверх обычного» {r2e:.3f} против {r2s:.3f} у SURP; разница коэффициентов разложения "
             f"{d.coef:+.2f} (p = {_p(d.p_value)})."), ""]


def robust_text(grid: pd.DataFrame, n_sue_main: int) -> str:
    """Вывод по таблице устойчивости: SURP-варианты и отдельно SUE (другая мера ожиданий)."""
    surp = grid[grid["surprise"] == "surprise"]
    k, n = int(surp["robust"].sum()), len(surp)
    bad = ", ".join(_variant_name(r) for r in surp[~surp["robust"]].itertuples(index=False))
    out = (f"С мерой SURP вывод H1 (знак и значимость) сохраняется во всех {n} вариантах: другие модели и окна, "
           "без винзоризации, подвыборки, кластеризация по компаниям." if k == n else
           f"С мерой SURP вывод H1 сохраняется в {k} из {n} вариантов; не сохраняется: {bad}.")
    sue = grid[grid["variant"] == "sue"]
    same = grid[grid["variant"] == "sue_sample"]
    if len(sue) and len(same):
        s, m = sue.iloc[0], same.iloc[0]
        if s["p_diff"] >= ALPHA_REPORT and s["p_b1"] >= ALPHA_REPORT and m["p_diff"] < ALPHA_REPORT:
            out += (f" С SUE (EPS против EPS того же квартала год назад) связи с CAR нет (разница третей "
                    f"{100 * s['diff']:+.2f} п.п., t = {s['t_diff']:.2f}), хотя на тех же {int(m['n_events'])} событиях "
                    f"SURP даёт {100 * m['diff']:+.2f} п.п. (t = {m['t_diff']:.2f}). Рынок реагирует на отклонение от "
                    "ожиданий аналитиков, а не на рост EPS год к году: это согласуется с H1 "
                    "(как и незначимый рост прибыли в регрессии). Поэтому SUE — только запасная мера: "
                    f"в основном расчёте она использована для {n_sue_main} событий без годного консенсуса.")
        else:
            out += (f" С SUE: разница третей {100 * s['diff']:+.2f} п.п. (p = {_p(s['p_diff'])}), "
                    f"b₁ = {s['b1']:.2f} (p = {_p(s['p_b1'])}).")
    return out


# --------------------------------------------------------------------------- report.md


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(out)


def _p(x: float) -> str:
    return "—" if pd.isna(x) else ("<0.001" if x < 0.001 else f"{x:.3f}")


def group_md(gt: pd.DataFrame, grouping: str, model: str, windows=("main", "drift")) -> str:
    g = gt[(gt["grouping"] == grouping) & (gt["model"] == model) & gt["window"].isin(windows)]
    g = g.assign(_w=g["window"].map({w: k for k, w in enumerate(windows)})).sort_values("_w", kind="mergesort")
    rows = []
    for r in g.itertuples(index=False):
        rows.append({"окно": f"{r.window} {WINDOW_NAMES.get(r.window, '')}", "группа": GROUP_NAMES.get(r.group, r.group),
                     "N": r.n, "ср. CAR, %": f"{100 * r.mean:+.2f}",
                     "медиана, %": "—" if pd.isna(r.median) else f"{100 * r.median:+.2f}",
                     "t": f"{r.t_stat:.2f}", "p(t)": _p(r.p_t),
                     "доля > 0": "—" if pd.isna(r.share_pos) else f"{r.share_pos:.2f}",
                     "p(знак)": _p(r.p_sign), "p(Уилк.)": _p(r.p_wilcoxon), "p(BMP)": _p(r.p_bmp)})
    return _md_table(pd.DataFrame(rows))


TERM_NAMES = {"const": "константа", "surprise": "SURP (b₁)", "rev_growth": "рост выручки (b₂)",
              "ni_growth": "рост прибыли (b₃)", "margin_change": "изменение маржи (b₄)"}


def regression_md(reg: pd.DataFrame) -> str:
    if reg.empty:
        return "Регрессия не посчитана: нет событий, у которых есть CAR, сюрприз и все показатели роста."
    specs = list(dict.fromkeys(reg["spec"]))
    terms = [t for t in ("surprise", "rev_growth", "ni_growth", "margin_change", "const") if t in set(reg["term"])]
    stars = lambda p: "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""  # noqa: E731
    rows = []
    for t in terms:
        row, row_t = {"": TERM_NAMES[t]}, {"": ""}
        for s in specs:
            x = reg[(reg["spec"] == s) & (reg["term"] == t)]
            row[s] = "" if x.empty else f"{x['coef'].iloc[0]:.4f}{stars(x['p_value'].iloc[0])}"
            row_t[s] = "" if x.empty else f"({x['t_stat'].iloc[0]:.2f})"
        rows += [row, row_t]
    for lab, col, f in (("N", "n", "{:d}"), ("кластеров (недель)", "n_clusters", "{:d}"),
                        ("R²", "r2", "{:.3f}"), ("R² скорр.", "r2_adj", "{:.3f}")):
        rows.append({"": lab, **{s: f.format(reg.loc[reg["spec"] == s, col].iloc[0]) for s in specs}})
    return _md_table(pd.DataFrame(rows))


WIDE_WINDOWS = ("run_up", "pre_event", "main", "drift", "long")


def wide_window_md(car_tests: pd.DataFrame, gt: pd.DataFrame, model: str) -> list[str]:
    """Раздел «Широкое окно» (замечание преподавателя): средний CAR всех событий и третей сюрприза
    от −10 до +20 торговых дней. Пусто, если широкие окна не заданы в config.yaml."""
    wins = [w for w in WIDE_WINDOWS if w in set(car_tests["window"])]
    if "run_up" not in wins:
        return []
    ct = car_tests[car_tests["model"] == model].set_index("window")
    rows = [{"окно": f"{w} {WINDOW_NAMES[w]}", "N": int(ct.loc[w, "n"]), "ср. CAR, %": f"{100 * ct.loc[w, 'mean']:+.2f}",
             "t": f"{ct.loc[w, 't_stat']:.2f}", "p(t)": _p(ct.loc[w, "p_t"]), "p(BMP)": _p(ct.loc[w, "p_bmp"])}
            for w in wins]
    g = gt[(gt["grouping"] == "surprise_tercile") & (gt["model"] == model)].set_index(["group", "window"])

    def diff(w):
        return g.loc[("high_minus_low", w)] if ("high_minus_low", w) in g.index else None

    ru, mn = diff("run_up"), diff("main")
    text = []
    if ru is not None and mn is not None:
        sig = ru["p_t"] < ALPHA_REPORT
        text = [f"За 10 торговых дней до отчёта разница «верхняя − нижняя треть» — {100 * ru['mean']:+.2f} п.п. "
                f"(t = {ru['t_stat']:.2f}, p = {_p(ru['p_t'])}), в окне [0; +1] — {100 * mn['mean']:+.2f} п.п. "
                f"(t = {mn['t_stat']:.2f}). "
                + ("До отчёта цена уже частично двигалась в сторону будущего сюрприза: часть информации "
                   "рынок получал раньше (прогнозы, отчёты конкурентов, утечки), но основная реакция — в дни отчёта."
                   if sig and np.sign(ru["mean"]) == np.sign(mn["mean"]) else
                   "До отчёта цена не «знала» будущий сюрприз: значимой разницы между третями нет, "
                   "реакция начинается в день 0."), ""]
    return ["## Широкое окно: что было до и после отчёта", "",
            "Кроме основного окна [0; +1], CAR считается за 10 торговых дней до отчёта [−10; −1] и за весь период "
            "[−10; +20]. Окна начинаются с −10, потому что оценочное окно модели кончается на −11.", "",
            _md_table(pd.DataFrame(rows)), "",
            "По третям сюрприза:", "",
            group_md(gt, "surprise_tercile", model, windows=tuple(wins)), "", *text,
            "Кривые CAR по дням от −10 до +20 — на графике «CAR по третям сюрприза» выше.", ""]


def drift_md(gt: pd.DataFrame, windows_cfg: dict) -> list[str]:
    """Раздел «RQ4. Дрейф»: разница третей в окне drift во всех посчитанных моделях, а не только в основной."""
    g = gt[(gt["grouping"] == "surprise_tercile") & (gt["group"] == "high_minus_low") & (gt["window"] == "drift")]
    if g.empty:
        return []
    rows = [{"модель": MODEL_NAMES.get(r.model, r.model), "N": r.n, "верхняя − нижняя, п.п.": f"{100 * r.mean:+.2f}",
             "t": f"{r.t_stat:.2f}", "p": _p(r.p_t)} for r in g.itertuples(index=False)]
    sig = g[g["p_t"] < ALPHA_REPORT]
    if sig.empty:
        text = ("Ни в одной модели разница не значима на 5%: дрейф не обнаружен. Это не доказывает, что его нет: "
                "выборка небольшая.")
    elif len(sig) == len(g):
        text = "Разница значима на 5% во всех моделях."
    else:
        names = ", ".join(MODEL_NAMES.get(m, m) for m in sig["model"])
        text = (f"Результат зависит от модели: разница значима на 5% в {len(sig)} из {len(g)} ({names}), в остальных — нет. "
                "Поэтому устойчивого дрейфа мы не нашли, но и утверждать, что его нет, нельзя.")
    start, end = windows_cfg["drift"]
    return ["## RQ4. Дрейф после отчёта", "",
            f"Продолжает ли цена двигаться в сторону сюрприза в окне [+{start}; +{end}]: разница CAR "
            "«верхняя − нижняя треть» (тест Уэлча) в разных моделях нормальной доходности.", "",
            _md_table(pd.DataFrame(rows)), "", text, ""]


SECTOR_NAMES = {"Technology": "Технологии", "Financials": "Финансы", "Health Care": "Здравоохранение",
                "Consumer": "Потребительский", "Industrials": "Промышленность", "Energy": "Энергетика", "all": "все"}


def consensus_md(ca: pd.DataFrame) -> list[str]:
    """Раздел «Точность консенсуса» (замечание преподавателя про имена аналитиков)."""
    if ca.empty:
        return []

    def fmt(d, first):
        return _md_table(pd.DataFrame([{first: SECTOR_NAMES.get(r.key, r.key), "N": r.n,
                                         "EPS выше конс.": f"{100 * r.share_beat:.0f}%",
                                         "ниже": f"{100 * r.share_miss:.0f}%",
                                         "медиана сюрприза": f"{r.median_surprise_pct:+.1f}%",
                                         "ср. ошибка, % цены": f"{100 * r.mean_surp:+.3f}",
                                         "ср. |ошибка|, % цены": f"{100 * r.mean_abs_surp:.3f}",
                                         "t (смещение)": f"{r.t_bias:.2f}"} for r in d.itertuples(index=False)]))

    top = ca[ca["level"].isin(["all", "sector"])]
    tick = ca[ca["level"] == "ticker"].sort_values("mean_abs_surp")
    a = ca[ca["level"] == "all"].iloc[0]
    best = ", ".join(tick["key"].head(5))
    worst = ", ".join(tick["key"].tail(5)[::-1])
    unbiased = ", ".join(tick.loc[tick["p_bias"] >= ALPHA_REPORT, "key"]) or "нет"
    return ["## Точность консенсуса аналитиков", "",
            "Alpha Vantage отдаёт консенсус — среднюю оценку всех аналитиков, без имён и без оценок отдельных "
            "аналитиков. Поэтому «какому аналитику верить» по этим данным не проверить (нужны поимённые "
            "оценки, например I/B/E/S Detail через WRDS — платно). Проверяем, насколько точен сам консенсус "
            "по секторам и компаниям. Ошибка = SURP = (EPS − консенсус) / цена; > 0 — консенсус занижен.", "",
            fmt(top, "сектор"), "",
            f"Консенсус систематически занижен: EPS выше консенсуса в {100 * a.share_beat:.0f}% событий, "
            f"средняя ошибка значимо больше нуля (t = {a.t_bias:.2f}). Компании «бьют» прогноз так часто, что "
            "превышение консенсуса — норма, и рынок реагирует на его размер, а не на сам факт beat. "
            f"Точнее всего консенсус у {best}; менее точен у {worst}. Без значимого смещения: {unbiased}.", ""]


def build_report(res: dict, cfg: Config, out_dir: Path, rob: dict | None = None) -> Path:
    """output/report.md: выборка, группы, регрессия, RQ5, карточки и (если дан rob) проверки этапа 4."""
    model = cfg.analysis["model"]
    t, gt, reg, par = res["table"], res["group_tests"], res["regression"], res["paradox"]
    ev = res["events"]
    src = t["surprise_source"].value_counts().to_dict()
    from .provenance import provenance_md

    source_names = " / ".join({"alphavantage": "Alpha Vantage"}.get(s, s) for s in res["earnings_sources"])
    drift_tests = gt
    if rob is not None:   # с проверками этапа 4 есть и CAR отраслевой моделью
        from .stats import group_tests

        drift_tests = group_tests(rob["car_all"], res["groups"], ev)

    lines = ["# Earnings Analyzer — отчёт", "",
             *(provenance_md(res["provenance"]) if "provenance" in res else []),
             "Создан командой `python -m src.main report` со снимка `data/snapshot/`. Все числа ниже "
             "пересчитываются этой командой; руками не правятся.", "",
             "## Выборка", "",
             f"* Событий всего: {len(ev)}, в расчёте (status = ok): {int((ev['status'] == 'ok').sum())}.",
             f"* Мера сюрприза: консенсус {source_names} — {src.get('consensus', 0)}, "
             f"SUE (нет годного консенсуса) — {src.get('sue', 0)}, нет ни того, ни другого — {src.get('none', 0)}.",
             f"* Рост прибыли: посчитан у {int((t['ni_growth_flag'] == 'ok').sum())}, база около нуля — "
             f"{int((t['ni_growth_flag'] == 'small_base').sum())}, нет квартала год назад в XBRL — "
             f"{int((t['ni_growth_flag'] == 'missing').sum())}.",
             f"* Основная модель: {model}; основное окно CAR [0; +1] (при неизвестном времени [−1; +1]).", "",
             "## RQ1. CAR по третям сюрприза", "",
             "Трети — по сюрпризу SURP = (EPS − консенсус) / P(−2) среди всех событий в расчёте "
             "(без годного консенсуса — SUE). Компании чаще превышают консенсус, чем не дотягивают до него, "
             f"поэтому нижняя треть — это не только промахи: EPS ниже консенсуса у "
             f"{int((t['beat_miss'] == 'miss').sum())} событий из {len(t)}.", "",
             group_md(gt, "surprise_tercile", model), "",
             "![CAR по группам](figures/car_by_group.png)", "",
             *(wide_window_md(res["car_tests"], gt, model) if "car_tests" in res else []),
             *drift_md(drift_tests, cfg.windows),
             "## CAR по факту beat / miss (EPS выше / ниже консенсуса)", "",
             group_md(gt, "beat_miss", model), "",
             *(consensus_md(res["consensus_accuracy"]) if "consensus_accuracy" in res else []),
             "## RQ2–RQ3. Регрессия CAR основного окна", "",
             "CAR = a + b₁·SURP + b₂·рост выручки + b₃·рост прибыли + b₄·изменение маржи + FE квартала. "
             "Одна выборка для всех спецификаций; переменные винзоризованы по 1/99%; ошибки кластеризованы "
             "по календарной неделе даты отчёта. В скобках t-статистики; * p < 0.1, ** p < 0.05, *** p < 0.01. "
             "Коэффициенты в долях: b₁ = 1 означает, что сюрприз в 1% цены сдвигает CAR на 1 п.п.", "",
             regression_md(reg), "",
             "![SURP против CAR](figures/surp_vs_car.png)", ""]
    q = rq5_share(par)
    a = cfg.analysis
    lines += ["## RQ5. «Прибыль растёт, цена падает»", "",
              f"Событий с ростом прибыли > {100 * float(a['paradox_min_ni_growth']):.0f}% г/г и CAR < "
              f"{_pct(float(a['paradox_max_car']), 0).lstrip('+')}: {q['n']}. Из них негативный сюрприз EPS — {q['neg_surprise']}, "
              f"падение маржи — {q['margin_down']}, хотя бы одно из двух — {q['either']}"
              + (f" ({100 * q['share_either']:.0f}%)." if q["n"] else "."), ""]
    if len(par):
        rows = [{"событие": f"[{r.event_id}](cases/{r.event_id}.md)", "CAR, %": f"{100 * r.car:+.1f}",
                 "прибыль г/г": f"{100 * r.ni_growth:+.0f}%",
                 "сюрприз EPS": (f"{r.eps_surprise_pct:+.1f}%" if r.surprise_source == "consensus"
                                 else f"нет консенсуса, SUE {100 * r.sue:+.2f}% цены" if r.surprise_source == "sue"
                                 else "—"),
                 "маржа, п.п.": "—" if pd.isna(r.margin_change) else f"{100 * r.margin_change:+.1f}"}
                for r in par.itertuples(index=False)]
        lines += [_md_table(pd.DataFrame(rows)), ""]
    if rob is not None:
        lines += stage4_md(rob, cfg)
    lines += ["## Что этот отчёт не показывает", "",
              "* Связь, а не причинность. Прогноз компании (guidance), выручка против консенсуса и другие "
              "новости дня в модели не учтены.",
              "* Консенсус Alpha Vantage — скорректированный (non-GAAP) EPS; для некоторых компаний факт в "
              "источнике — GAAP. Списки ручных исключений — config.yaml (`surprise.exclude_consensus`).",
              "* Выборка — 30 крупных компаний S&P 500, доживших до конца периода (ошибка выжившего); "
              "на малые компании выводы не переносятся.",
              "* t-тест разницы третей не учитывает корреляцию событий одной недели; регрессия её учитывает "
              "(кластеры), перестановочный тест не опирается на нормальность.",
              "* Полный список ограничений и мер — PROJECT.md.", ""]
    out = out_dir / "report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
