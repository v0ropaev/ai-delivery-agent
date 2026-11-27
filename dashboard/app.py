"""Дашборд метрик ИИ-агента поставки задач (ДЗ 3). Запуск: streamlit run dashboard/app.py

Все значения считает delivery_agent.metrics по CSV-снимку журнала data/snapshot — те же числа выдаёт
`uv run delivery-agent metrics`. Определения и правила расчёта — docs/metrics.md.
"""

from __future__ import annotations

import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from delivery_agent import metrics as M  # noqa: E402

# Палитра: эталонная из dataviz-скилла (проверена валидатором), статусные цвета — только для статуса
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
GOOD, WARN, BAD = "#0ca30c", "#fab219", "#d03b3b"
OUTCOMES = {
    "review_cycles_exceeded": "предревью не сошлось за 3 цикла",
    "escalated_incomplete": "3 раунда уточнений без DoR",
    "escalated_by_customer": "заказчик передал лиду как есть",
    "hotfix_escalated": "инцидент — эскалация лиду",
    "llm_unavailable_handoff": "LLM недоступна → человеку",
    "tracker_error": "ошибка GitHub",
    "size_refused": "PR больше 1000 строк",
    "internal_error": "внутренняя ошибка",
    "llm_unavailable": "LLM недоступна",
    "dependency_error": "ошибка внешнего сервиса",
}
STATUS = {"ok": ("✅", "в норме"), "warn": ("⚠️", "близко к границе"), "bad": ("⛔", "нужно внимание"), "na": ("·", "нет данных")}
RELEASES = [(date(2026, 11, 2), "v1.1"), (date(2026, 11, 16), "v1.2")]
INCIDENT = (date(2026, 11, 12), "сбой провайдера LLM")
MSK = "Europe/Moscow"

st.set_page_config(page_title="Агент поставки задач — метрики", page_icon="📊", layout="wide")


def snapshot_stamp() -> float:
    """Время изменения файлов снимка: новый снимок в репозитории сразу сбрасывает кеш."""
    return max((f.stat().st_mtime for f in M.SNAPSHOT.glob("*.csv")), default=0.0)


@st.cache_data
def load(include_synthetic: bool, stamp: float) -> dict[str, pd.DataFrame]:
    return M.load(M.SNAPSHOT, include_synthetic)


def fig_base(title: str, unit: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=INK), x=0, xanchor="left"),
        height=300,
        margin=dict(l=8, r=8, t=44, b=8),
        plot_bgcolor="#fcfcfb",
        paper_bgcolor="#fcfcfb",
        font=dict(color=INK2, size=12),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, font=dict(size=11)),
        yaxis=dict(title=dict(text=unit, font=dict(size=11)), gridcolor=GRID, zeroline=False, rangemode="tozero"),
        xaxis=dict(gridcolor=GRID, showgrid=False, tickformat="%d.%m"),
    )
    return fig


def ref_line(fig: go.Figure, y: float | None, label: str, dash: str) -> None:
    if y is None:
        return
    fig.add_hline(
        y=y,
        line=dict(color=INK2, width=1.2, dash=dash),
        annotation_text=label,
        annotation_position="top left",
        annotation_font=dict(size=11, color=INK2),
    )


def markers(fig: go.Figure, start: date, end: date) -> None:
    for d, v in RELEASES:
        if start <= d <= end:
            fig.add_vline(x=pd.Timestamp(d), line=dict(color=GRID, width=1.5))
            fig.add_annotation(
                x=pd.Timestamp(d),
                y=0.0,
                yref="paper",
                text=f"выпуск {v}",
                showarrow=False,
                bgcolor="rgba(252,252,251,0.85)",
                font=dict(size=10, color=INK2),
                xanchor="left",
                yanchor="bottom",
            )
    d, label = INCIDENT
    if start <= d <= end:
        fig.add_vline(x=pd.Timestamp(d), line=dict(color=BAD, width=1.2, dash="dot"))
        fig.add_annotation(
            x=pd.Timestamp(d),
            y=0.9,
            yref="paper",
            text=f"⛔ {label}",
            showarrow=False,
            bgcolor="rgba(252,252,251,0.85)",
            font=dict(size=10, color=BAD),
            xanchor="right",
            yanchor="top",
        )


def weekly_line(wk: pd.DataFrame, key: str, title: str, start: date, end: date, color: str = S1) -> go.Figure:
    m = M.BY_KEY[key]
    fig = fig_base(title, m.unit)
    data = wk.dropna(subset=[key])
    fig.add_trace(
        go.Scatter(
            x=data["week"],
            y=data[key],
            mode="lines+markers",
            name=m.title,
            line=dict(color=color, width=2),
            marker=dict(size=8),
            hovertemplate=f"неделя с %{{x|%d.%m}}: %{{y:.1f}} {m.unit}<extra></extra>",
        )
    )
    ref_line(fig, m.target, f"цель {'≤' if m.direction == 'down' else '≥'} {m.target:g} {m.unit}", "dash")
    if m.baseline is not None:
        ref_line(fig, m.baseline, f"AS-IS {m.baseline:g} {m.unit}", "dot")
    markers(fig, start, end)
    fig.update_layout(showlegend=False)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ------------------------------------------------------------------ фильтры

st.title("ИИ-агент поставки задач — мониторинг")
st.caption(
    "Процесс «Поставка задачи разработки»: квалификация заявок и предревью merge request. "
    "Метрики процесса и агента, цели TO-BE и исходное состояние AS-IS из ДЗ 1. "
    "[Определения и правила расчёта](https://github.com/v0ropaev/ai-delivery-agent/blob/main/docs/metrics.md) · "
    "[Код агента](https://github.com/v0ropaev/ai-delivery-agent)"
)

c1, c2, c3 = st.columns([2, 2, 3])
include_syn = c2.toggle(
    "Синтетическая история",
    value=True,
    help="История за 6 недель сгенерирована по реальным замерам агента; реальные запуски — песочница, 27.11.2026",
)
frames_all = load(include_syn, snapshot_stamp())
runs_all = frames_all["runs"]
if runs_all.empty:
    st.warning("Нет данных в data/snapshot. Выполните `uv run delivery-agent export` и `uv run delivery-agent synthetic`.")
    st.stop()
dmin = runs_all["started_at"].min().tz_convert(MSK).date()
dmax = runs_all["started_at"].max().tz_convert(MSK).date()
rng = c1.date_input("Период", value=(dmin, dmax), min_value=dmin, max_value=dmax, format="DD.MM.YYYY")
start_d, end_d = rng if isinstance(rng, tuple) and len(rng) == 2 else (dmin, dmax)
start = pd.Timestamp(datetime.combine(start_d, time.min), tz=MSK).tz_convert("UTC")
end = pd.Timestamp(datetime.combine(end_d + timedelta(days=1), time.min), tz=MSK).tz_convert("UTC")
prev_start, prev_end = start - (end - start), start

cur = M.period(frames_all, start, end)
prev = M.period(frames_all, prev_start, prev_end)
vals, pvals = M.compute(cur), M.compute(prev)
ops = M.ops_runs(cur["runs"])
real_n = int((ops["is_synthetic"] == 0).sum())
fresh = runs_all["started_at"].max().tz_convert(MSK)
c3.markdown(
    f"**Данные актуальны на** {fresh:%d.%m.%Y %H:%M} МСК  \n"
    f"Период: {start_d:%d.%m}–{end_d:%d.%m.%Y} · запусков {vals['n_runs']} (реальных {real_n}) · "
    f"заявок {vals['n_tasks']} · PR {vals['n_reviews']}  \nСравнение — с предыдущим периодом той же длины."
)

# ------------------------------------------------------------------ KPI

st.subheader("Состояние процесса")
attention = []
groups = ["Результативность", "Качество", "Эффективность", "Надёжность"]
cols = st.columns(4)
for col, g in zip(cols, groups, strict=True):
    col.markdown(f"**{g}**")
    for m in [x for x in M.METRICS if x.group == g]:
        v, pv = vals.get(m.key), pvals.get(m.key)
        status = M.status_of(m.key, v)
        icon, word = STATUS[status]
        shown = "—" if v is None else f"{m.fmt.format(v)} {m.unit}"
        dunit = "п. п." if m.unit == "%" else m.unit
        delta = None if v is None or pv is None else f"{v - pv:+.1f} {dunit} к пред. периоду"
        col.metric(m.title, shown, delta, delta_color="inverse" if m.direction == "down" else "normal")
        base = f" · AS-IS {m.baseline:g} {m.unit}" if m.baseline is not None else ""
        col.caption(f"{icon} {word} · цель {'≤' if m.direction == 'down' else '≥'} {m.target:g} {m.unit}{base}")
        if status in ("bad", "warn"):
            attention.append(f"{icon} **{m.title}**: {shown} при цели {'≤' if m.direction == 'down' else '≥'} {m.target:g} {m.unit}")

rep = M.repeated_errors(cur["runs"])
with st.container(border=True):
    st.markdown("**Где нужно внимание человека**")
    items = list(attention)
    items += [
        f"🔁 Повторяющаяся ошибка **{r.error_type}** на шаге **{r.error_stage}**: {r['count']} раз, последний {r['last'].tz_convert(MSK):%d.%m %H:%M}"
        for _, r in rep.iterrows()
    ]
    if vals["n_errors"]:
        items.append(f"Технических сбоев за период: **{vals['n_errors']}** — разбор во вкладке «Сбои и разбор».")
    st.markdown("\n".join(f"- {x}" for x in items) if items else "Все метрики в пределах целей, повторяющихся ошибок нет.")

wk = M.weekly(cur)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Квалификация", "Предревью", "Надёжность и стоимость", "Сбои и разбор", "Качество на эталоне", "Данные и определения"]
)

# ------------------------------------------------------------------ квалификация
with tab1:
    a, b = st.columns(2)
    with a:
        show(weekly_line(wk, "lead_time_h", "Время квалификации: заявка → карточка, медиана по неделям", start_d, end_d))
    with b:
        show(weekly_line(wk, "dor_ready", "Карточки, готовые к работе (DoR пройден)", start_d, end_d))
    a, b = st.columns(2)
    with a:
        m = M.BY_KEY["rounds"]
        fig = fig_base("Раундов уточнения на карточку", m.unit)
        d = wk.dropna(subset=["rounds"])
        fig.add_trace(
            go.Bar(
                x=d["week"],
                y=d["rounds"],
                marker=dict(color=S1, cornerradius=4),
                name=m.title,
                hovertemplate="неделя с %{x|%d.%m}: %{y:.2f}<extra></extra>",
            )
        )
        ref_line(fig, m.target, f"цель ≤ {m.target:g}", "dash")
        markers(fig, start_d, end_d)
        fig.update_layout(showlegend=False, bargap=0.35)
        show(fig)
    with b:
        show(weekly_line(wk, "lead_no_edit", "Пакеты, принятые тимлидом без правок", start_d, end_d))
    tasks = M.task_table(cur["events"])
    created = tasks[tasks["created"].notna()]
    st.caption(
        f"Заявок за период: {len(tasks)}, карточек создано: {len(created)}, отклонено лидом: {int(tasks['rejected'].sum())}, "
        f"без решения (ждут ответа, отменены, ручная квалификация): {len(tasks) - len(created) - int(tasks['rejected'].sum())}. "
        f"p90 времени квалификации: {M._q(created['lead_time_h'], 0.9) or 0:.1f} ч. Незавершённые заявки в медиану не входят."
    )

# ------------------------------------------------------------------ предревью
with tab2:
    a, b = st.columns(2)
    with a:
        show(weekly_line(wk, "precision", "Полезные замечания предревью (1 − ложные / опубликованные)", start_d, end_d))
    with b:
        show(weekly_line(wk, "clean2", "PR, дошедшие до ревьюера без blocker за ≤ 2 цикла", start_d, end_d))
    a, b = st.columns(2)
    ev = cur["events"]
    pub = ev[ev["kind"] == "review_published"].copy()
    with a:
        fig = fig_base("Опубликованные замечания по меткам, по неделям", "шт.")
        if not pub.empty:
            pub["week"] = pub["ts"].dt.tz_convert(MSK).dt.tz_localize(None).dt.to_period("W-SUN").dt.start_time
            for lbl, color in (("blocker", S1), ("nit", S2), ("later", S3)):
                s = pub.groupby("week")["payload"].apply(lambda x, k=lbl: sum(p.get(k, 0) for p in x))
                fig.add_trace(
                    go.Bar(
                        x=s.index,
                        y=s.values,
                        name=lbl,
                        marker=dict(color=color, line=dict(color="#fcfcfb", width=2)),
                        hovertemplate=f"{lbl}: %{{y}}<extra></extra>",
                    )
                )
        fig.update_layout(barmode="stack", bargap=0.35)
        show(fig)
    with b:
        rv = M.review_table(ev)
        fig = fig_base("Циклов предревью до завершения", "PR")
        if not rv.empty:
            cnt = rv["cycles"].dropna().astype(int).value_counts().sort_index()
            fig.add_trace(
                go.Bar(
                    x=[f"{i} цикл" if i == 1 else f"{i} цикла" for i in cnt.index],
                    y=cnt.values,
                    marker=dict(color=S1, cornerradius=4),
                    text=cnt.values,
                    textposition="outside",
                    hovertemplate="%{x}: %{y} PR<extra></extra>",
                )
            )
        fig.update_layout(showlegend=False, bargap=0.45, hovermode="closest")
        show(fig)
    st.caption(
        "Ложные замечания отмечает автор PR кнопкой «Ложное N» в Telegram. Повторные циклы следуют правилу двух раундов: новые nit не добавляются."
    )

# ------------------------------------------------------------------ надёжность
with tab3:
    a, b = st.columns(2)
    with a:
        ds = M.daily_success(cur["runs"])
        fig = fig_base("Успешные запуски агента по дням (SLI)", "%")
        fig.add_trace(
            go.Scatter(
                x=pd.to_datetime(ds["day"]),
                y=ds["success"],
                mode="lines+markers",
                name="успешные запуски",
                line=dict(color=S1, width=2),
                marker=dict(size=8),
                customdata=ds[["runs", "errors"]],
                hovertemplate="%{x|%d.%m}: %{y:.1f}% (запусков %{customdata[0]}, сбоев %{customdata[1]})<extra></extra>",
            )
        )
        ref_line(fig, 95, "SLO ≥ 95%", "dash")
        markers(fig, start_d, end_d)
        fig.update_layout(showlegend=False, yaxis=dict(range=[60, 102], rangemode="normal"))
        show(fig)
    with b:
        total, failed = vals["n_runs"], vals["n_errors"]
        budget = 0.05 * total
        used = 100 * failed / budget if budget else 0
        st.markdown("**Бюджет ошибок за период** (SLO 95% → допускается 5% сбойных запусков)")
        st.progress(min(used, 100) / 100, text=f"израсходовано {used:.0f}%: {failed} сбоев из допустимых {budget:.0f}")
        lat = ops.assign(scn=ops["scenario"]).query("llm_calls > 0").groupby("scn")["duration_s"].quantile([0.5, 0.9]).unstack()
        lat.columns = ["p50, с", "p90, с"]
        names = {
            "intake": "заявка",
            "intake_answer": "ответ на уточнение",
            "lead_decision": "решение лида (правки)",
            "review": "предревью",
            "review_recheck": "перепроверка",
        }
        lat.index = [names.get(i, i) for i in lat.index]
        st.markdown("**Время ответа агента по сценариям** (цель p90 ≤ 30 с)")
        st.dataframe(lat.round(1), width="stretch")
        steps = cur["steps"]
        llm_steps = steps[steps["model"].notna()]
        fb = 100 * (llm_steps["status"] == "fallback").mean() if len(llm_steps) else 0
        st.metric(
            "Вызовы, ушедшие на резервную модель", f"{fb:.1f} %", help="Основная модель не ответила, ответила резервная (другой провайдер)"
        )
    a, b = st.columns(2)
    with a:
        show(weekly_line(wk, "cost_intake", "Стоимость карточки (все запуски квалификации / созданные карточки)", start_d, end_d))
    with b:
        show(weekly_line(wk, "cost_review", "Стоимость предревью PR (все циклы / завершённые PR)", start_d, end_d))
    st.caption(f"Стоимость — по фактическому usage OpenRouter, пересчёт по курсу {M.USD_RUB:g} ₽/$. Учитываются и неуспешные попытки.")

# ------------------------------------------------------------------ сбои
with tab4:
    fl = M.failures(cur["runs"])
    a, b = st.columns([3, 2])
    with a:
        fig = fig_base("Сбои и передачи человеку по шагам графа навыков", "запусков")
        if not fl.empty:
            fl["where"] = fl["outcome"].map(OUTCOMES).fillna(fl["outcome"]) + fl["error_stage"].map(
                lambda x: f" ({x})" if isinstance(x, str) else ""
            )
            cnt = fl.groupby(["where", "kind"]).size().reset_index(name="n").sort_values("n")
            for kind, color in (("сбой", S2), ("плановая передача человеку", S1)):
                d = cnt[cnt["kind"] == kind]
                fig.add_trace(
                    go.Bar(
                        y=d["where"],
                        x=d["n"],
                        orientation="h",
                        name=kind,
                        marker=dict(color=color, line=dict(color="#fcfcfb", width=2)),
                        hovertemplate="%{y}: %{x}<extra></extra>",
                    )
                )
        fig.update_layout(
            barmode="stack",
            height=360,
            hovermode="closest",
            xaxis=dict(title="запусков", showgrid=True, gridcolor=GRID),
            yaxis=dict(title=None, gridcolor="rgba(0,0,0,0)"),
        )
        show(fig)
    with b:
        st.markdown("**Повторяющиеся ошибки** (одинаковые шаг и тип ≥ 2 раз)")
        if rep.empty:
            st.write("нет")
        else:
            r2 = rep.copy()
            r2["first"] = r2["first"].dt.tz_convert(MSK).dt.strftime("%d.%m %H:%M")
            r2["last"] = r2["last"].dt.tz_convert(MSK).dt.strftime("%d.%m %H:%M")
            st.dataframe(
                r2.rename(
                    columns={
                        "error_stage": "шаг",
                        "error_type": "тип",
                        "count": "раз",
                        "first": "первый",
                        "last": "последний",
                        "example": "пример",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
    st.markdown("**Журнал сбоев и передач человеку**")
    show_cols = ["started_at", "kind", "scenario", "entity_id", "error_stage", "error_type", "outcome", "error_message", "run_id"]
    tbl = fl[show_cols].copy()
    tbl["started_at"] = tbl["started_at"].dt.tz_convert(MSK).dt.strftime("%d.%m %H:%M:%S")
    tbl["outcome"] = tbl["outcome"].map(OUTCOMES).fillna(tbl["outcome"])
    tbl = tbl.fillna("—")
    st.dataframe(
        tbl.rename(
            columns={
                "started_at": "время МСК",
                "kind": "вид",
                "scenario": "сценарий",
                "entity_id": "заявка/PR",
                "error_stage": "шаг",
                "error_type": "тип",
                "outcome": "исход",
                "error_message": "сообщение",
            }
        ),
        width="stretch",
        hide_index=True,
        height=260,
    )
    st.markdown("**Трассировка запуска** — выберите запуск, чтобы увидеть путь по шагам графа навыков")
    options = fl.sort_values(["failed", "started_at"], ascending=[False, False])["run_id"].tolist()[:200]
    if options:
        rid = st.selectbox(
            "run_id",
            options,
            format_func=lambda r: (
                f"{r} · "
                + " · ".join(str(x) for x in fl.loc[fl["run_id"] == r, ["scenario", "entity_id", "error_type"]].iloc[0].fillna("").tolist())
            ),
        )
        tr = cur["steps"][cur["steps"]["run_id"] == rid][
            ["skill_id", "skill_name", "status", "model", "attempts", "duration_s", "cost_usd", "error"]
        ]
        st.dataframe(tr, width="stretch", hide_index=True)
    with st.expander("Как обнаруживается и разбирается сбой — пример 12.11.2026"):
        st.markdown(
            "1. **Обнаружение.** На графике SLI 12.11 успешность падает до 85% при SLO 95%, в блоке «Где нужно внимание» появляется "
            "повторяющаяся ошибка `LLMUnavailable` на шагах `A1` и `D2`.\n"
            "2. **Локализация.** В журнале сбоев все записи 12.11 — в окне 10:00–13:00 МСК, тип `LLMUnavailable`, сообщение "
            "`503 upstream unavailable`. Трассировка запуска показывает: шаг A1 сделал 4 попытки, основная модель вернула 5xx, "
            "резервная не ответила.\n"
            "3. **Влияние.** Сбойные заявки не потеряны: исход `llm_unavailable_handoff` — заявка сохранена и передана тимлиду "
            "на ручную квалификацию. Доля вызовов на резервной модели в этот день — 44% против 1% в среднем: большую часть "
            "запросов агент обработал через резерв.\n"
            "4. **Действия.** Проверить статус провайдера; при повторении — добавить третью резервную модель и алерт на рост "
            "доли fallback выше 10% за час. Случай добавить в тесты отказоустойчивости (`test_llm_unavailable_degrades_to_manual_handoff`)."
        )

# ------------------------------------------------------------------ эталон
with tab5:
    hist_path = ROOT / "eval" / "results" / "history.csv"
    if hist_path.exists():
        h = pd.read_csv(hist_path)
        last = h.iloc[-1]
        a, b, c, d = st.columns(4)
        a.metric("Квалификация: верный маршрут", f"{100 * last['intake_route_accuracy']:.0f} %")
        b.metric("Найденные инциденты", f"{100 * last['intake_incident_recall']:.0f} %")
        c.metric("Предревью: найденные blocker", f"{100 * last['review_blocker_recall']:.0f} %")
        d.metric("Ложные blocker на чистых диффах", f"{100 * last['review_false_blocker_rate']:.0f} %")
        st.caption(
            f"Последний прогон: {last['date']}, версия промптов {last['prompt_version']}, модели {last['model_fast']} / {last['model_strong']}, "
            f"стоимость прогона ${last['cost_usd']}. Набор: 24 заявки и 10 диффов с разметкой (eval/). Цель: маршрут ≥ 85%, инциденты 100%, blocker ≥ 90%, ложные blocker ≤ 10%."
        )
        st.dataframe(h, width="stretch", hide_index=True)
    else:
        st.write("Нет результатов: `uv run delivery-agent eval`.")

# ------------------------------------------------------------------ определения
with tab6:
    defs = pd.DataFrame(
        [
            {
                "Метрика": m.title,
                "Группа": m.group,
                "Ед.": m.unit,
                "Цель": f"{'≤' if m.direction == 'down' else '≥'} {m.target:g}",
                "AS-IS": "—" if m.baseline is None else f"{m.baseline:g}",
                "Значение за период": "—" if vals.get(m.key) is None else m.fmt.format(vals[m.key]),
            }
            for m in M.METRICS
        ]
    )
    st.dataframe(defs, width="stretch", hide_index=True)
    comp = runs_all.assign(источник=runs_all["is_synthetic"].map({0: "реальные (песочница)", 1: "синтетические"}))
    st.markdown("**Состав данных**")
    st.dataframe(comp.groupby(["источник", "scenario"]).size().unstack(fill_value=0), width="stretch")
    st.caption(
        "Реальные запуски — живые прогоны агента в песочнице (включая прогоны эталонного набора, они исключены из метрик эксплуатации). "
        "Синтетическая история помечена is_synthetic=1 и отключается переключателем вверху."
    )
    st.download_button(
        "Скачать журнал запусков за период (CSV)", ops.drop(columns=["failed"]).to_csv(index=False).encode("utf-8"), "runs.csv", "text/csv"
    )
