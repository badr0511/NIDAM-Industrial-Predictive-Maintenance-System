"""NIDAM Industrial Control Dashboard. Run: py -m streamlit run app.py"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core import (
    NUMERIC,
    STATUS_COLORS,
    load_bundle,
    predict_proba,
    recommendations,
    reference_rules,
    status_for,
)
from simulator import COLUMNS, LIMITS, MotorSimulator

st.set_page_config(
    page_title="NIDAM · Predictive Maintenance",
    layout="wide",
    initial_sidebar_state="expanded",
)

INK, MUTED, HAIR, SLATE = "#111827", "#4B5563", "#D1D5DB", "#334155"

UI_TEXT = {
    "EN": {
        "title": "NIDAM · Predictive Maintenance Console",
        "subtitle": "Simulated critical motor telemetry (AI4I 2020 schema) · Decision-support prototype",
        "lang_label": "Language / Langue",
        "scenario_label": "Operating scenario",
        "scenarios": {
            "normal": "Normal operation",
            "stress": "Stress scenario",
            "manual": "Manual",
        },
        "class_label": "Machine quality class",
        "manual_title": "Manual sensor override",
        "advance": "Advance +1 step",
        "live": "Live telemetry stream",
        "interval": "Refresh interval (s)",
        "reset": "Reset simulation",
        "manual_preview": "Manual Preview",
        "step_prefix": "Step #",
        "unit_label": "UNIT",
        "class_short": "CLASS",
        "mode_label": "MODE",
        "sensors": [
            ("Air Temp", "Air temperature [K]", "K"),
            ("Process Temp", "Process temperature [K]", "K"),
            ("Speed", "Rotational speed [rpm]", "rpm"),
            ("Torque", "Torque [Nm]", "Nm"),
            ("Tool Wear", "Tool wear [min]", "min"),
        ],
        "baseline_med": "Baseline median",
        "status_badge": {
            "Normal": "NOMINAL OPERATION",
            "Watch": "EARLY WARNING",
            "Alert": "CRITICAL FAILURE RISK",
        },
        "threshold_info": "Alert threshold: <b>{thr:.0f}%</b> · Watch from: <b>{watch:.0f}%</b>",
        "pred_label": "Predicted label: <b>Machine failure = {pred}</b>",
        "recs_title": "Recommended maintenance actions",
        "tabs": [
            "Live telemetry & trends",
            "Data record & diagnostic rules",
            "Model validation",
        ],
        "need_steps": "Click 'Advance +1 step' or enable 'Live telemetry stream' in the left console.",
        "risk_title": "Failure risk trajectory",
        "risk_y": "Probability (%)",
        "step_x": "Telemetry step",
        "alert_line": "Alert ({thr:.0f}%)",
        "watch_line": "Watch ({watch:.0f}%)",
        "trends_title": "Sensor time-series (Y-axis bounded to safe operating/dataset limits)",
        "pos_title": "Current operating point vs. training distribution",
        "latest_pkt": "Latest telemetry packet (AI4I 2020 schema)",
        "rules_title": "Physical reference rules (explanatory diagnostics only; excluded from model features)",
        "history_title": "Session telemetry log",
        "export_csv": "Export telemetry log (CSV)",
        "model_summary": (
            "Random Forest trained on <b>{n_train:,}</b> samples and evaluated on <b>{n_test:,}</b> held-out samples. "
            "Decision threshold (<b>{thr:.2f}</b>) optimized for F1 via 5-fold cross-validation."
        ),
        "cm_title": "Confusion matrix (test split)",
        "fi_title": "Feature importance",
    },
    "FR": {
        "title": "NIDAM · Console de Maintenance Prédictive",
        "subtitle": "Télémétrie moteur simulée (schéma AI4I 2020) · Prototype d'aide à la décision",
        "lang_label": "Langue / Language",
        "scenario_label": "Scénario d'exploitation",
        "scenarios": {
            "normal": "Fonctionnement normal",
            "stress": "Scénario de contrainte",
            "manual": "Manuel",
        },
        "class_label": "Classe qualité machine",
        "manual_title": "Réglage manuel des capteurs",
        "advance": "Avancer d'un pas (+1)",
        "live": "Flux télémétrie en direct",
        "interval": "Intervalle de rafraîchissement (s)",
        "reset": "Réinitialiser la simulation",
        "manual_preview": "Aperçu manuel",
        "step_prefix": "Étape #",
        "unit_label": "UNITÉ",
        "class_short": "CLASSE",
        "mode_label": "MODE",
        "sensors": [
            ("Temp. Air", "Air temperature [K]", "K"),
            ("Temp. Procédé", "Process temperature [K]", "K"),
            ("Vitesse", "Rotational speed [rpm]", "rpm"),
            ("Couple", "Torque [Nm]", "Nm"),
            ("Usure Outil", "Tool wear [min]", "min"),
        ],
        "baseline_med": "Médiane référence",
        "status_badge": {
            "Normal": "FONCTIONNEMENT NOMINAL",
            "Watch": "SURVEILLANCE",
            "Alert": "RISQUE CRITIQUE DE PANNE",
        },
        "threshold_info": "Seuil alerte : <b>{thr:.0f}%</b> · Surveillance dès : <b>{watch:.0f}%</b>",
        "pred_label": "Prédiction : <b>Machine failure = {pred}</b>",
        "recs_title": "Actions de maintenance recommandées",
        "tabs": [
            "Télémétrie & tendances",
            "Enregistrement & règles",
            "Validation du modèle",
        ],
        "need_steps": "Cliquez sur 'Avancer d'un pas (+1)' ou activez 'Flux télémétrie en direct' à gauche.",
        "risk_title": "Trajectoire du risque de panne",
        "risk_y": "Probabilité (%)",
        "step_x": "Pas de télémétrie",
        "alert_line": "Alerte ({thr:.0f}%)",
        "watch_line": "Surveillance ({watch:.0f}%)",
        "trends_title": "Évolution des capteurs (axe Y borné selon les limites opérationnelles)",
        "pos_title": "Point de fonctionnement vs. distribution d'entraînement",
        "latest_pkt": "Dernière trame télémétrique (schéma AI4I 2020)",
        "rules_title": "Règles physiques de référence (explicatives uniquement ; hors features du modèle)",
        "history_title": "Journal de télémétrie de la session",
        "export_csv": "Exporter l'historique (CSV)",
        "model_summary": (
            "Forêt aléatoire entraînée sur <b>{n_train:,}</b> échantillons et évaluée sur <b>{n_test:,}</b> échantillons de test. "
            "Seuil de décision (<b>{thr:.2f}</b>) optimisé pour le score F1 par validation croisée à 5 plis."
        ),
        "cm_title": "Matrice de confusion (jeu de test)",
        "fi_title": "Importance des variables",
    },
}

st.markdown(
    f"""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

html, body, .stApp {{
    font-family: 'IBM Plex Sans', system-ui, sans-serif;
    background-color: #F3F4F6 !important;
    color: {INK} !important;
}}

header[data-testid="stHeader"], footer {{ visibility: hidden; height: 0; }}
.block-container {{ padding-top: 1.3rem; padding-bottom: 2rem; max-width: 1360px; }}

section[data-testid="stSidebar"] {{
    background-color: #111827 !important;
    border-right: 1px solid #1F2937;
}}
section[data-testid="stSidebar"] * {{
    color: #F9FAFB !important;
}}
section[data-testid="stSidebar"] .stCaption {{
    color: #9CA3AF !important;
}}
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
    background-color: #1F2937 !important;
    border-color: #374151 !important;
}}
section[data-testid="stSidebar"] button {{
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border: none !important;
    font-weight: 600 !important;
    width: 100%;
}}
section[data-testid="stSidebar"] button:hover {{
    background-color: #1D4ED8 !important;
}}

.topbar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #FFFFFF;
    border: 1px solid {HAIR};
    border-top: 4px solid #111827;
    padding: 0.95rem 1.3rem;
    margin-bottom: 0.9rem;
}}
.topbar-title {{
    font-size: 1.5rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: {INK};
    margin: 0;
}}
.topbar-sub {{
    font-size: 0.86rem;
    color: {MUTED};
    margin-top: 0.2rem;
}}
.unit-badge {{
    font-family: 'IBM Plex Mono', monospace;
    background: #F3F4F6;
    border: 1px solid {HAIR};
    padding: 0.45rem 0.8rem;
    font-size: 0.82rem;
    color: {INK};
    text-align: right;
}}

.kpi-card {{
    background: #FFFFFF;
    border: 1px solid {HAIR};
    padding: 0.8rem 0.95rem;
}}
.kpi-label {{
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: {MUTED};
    font-weight: 600;
}}
.kpi-val {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.5rem;
    font-weight: 600;
    color: {INK};
    margin-top: 0.15rem;
}}
.kpi-unit {{
    font-size: 0.82rem;
    color: {MUTED};
    font-weight: 400;
}}
.kpi-ref {{
    font-size: 0.75rem;
    color: {MUTED};
    margin-top: 0.15rem;
}}

.panel {{
    background: #FFFFFF;
    border: 1px solid {HAIR};
    padding: 1.15rem 1.3rem;
    height: 100%;
}}
.status-panel {{
    border-left: 6px solid var(--accent);
}}
.status-pill {{
    display: inline-block;
    padding: 0.2rem 0.6rem;
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #FFFFFF;
    background: var(--accent);
    margin-bottom: 0.45rem;
}}
.status-big {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 3rem;
    font-weight: 600;
    line-height: 1.05;
    color: {INK};
}}
.status-meta {{
    color: {MUTED};
    font-size: 0.84rem;
    margin-top: 0.35rem;
}}
.track {{
    position: relative;
    height: 8px;
    background: #E5E7EB;
    margin-top: 0.9rem;
}}
.track .fill {{
    position: absolute;
    inset: 0 auto 0 0;
    background: var(--accent);
}}
.track .tick {{
    position: absolute;
    top: -4px;
    width: 2px;
    height: 16px;
    background: {INK};
}}

.panel h4 {{
    margin: 0 0 0.65rem 0;
    font-size: 1rem;
    font-weight: 700;
    color: {INK};
}}
.rec {{
    display: grid;
    grid-template-columns: 5.2rem 1fr;
    gap: 0.65rem;
    padding: 0.5rem 0;
    border-top: 1px solid #E5E7EB;
    font-size: 0.9rem;
    color: {INK};
}}
.rec:first-of-type {{ border-top: none; }}
.rec-tag {{
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 600;
    font-size: 0.78rem;
    padding: 0.15rem 0.4rem;
    background: #F3F4F6;
    border: 1px solid {HAIR};
    text-align: center;
    height: fit-content;
}}

button[data-baseweb="tab"] {{
    color: {MUTED} !important;
    font-weight: 600 !important;
    font-size: 0.94rem !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
    color: {INK} !important;
    border-bottom-color: #111827 !important;
}}
.stat {{
    border: 1px solid {HAIR};
    background: #FFFFFF;
    padding: 0.8rem 0.95rem;
}}
.stat .n {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.6rem;
    font-weight: 600;
    color: {INK};
}}
.stat .l {{
    color: {MUTED};
    font-size: 0.8rem;
}}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_bundle() -> dict:
    return load_bundle("model.joblib")


try:
    bundle = get_bundle()
except FileNotFoundError as e:
    st.error(f"{e} Then reload this page.")
    st.stop()

THR, RANGES = bundle["threshold"], bundle["ranges"]

if "lang" not in st.session_state:
    st.session_state.lang = "EN"
if "sim" not in st.session_state:
    st.session_state.sim = MotorSimulator(seed=7)
    st.session_state.hist = []
if "live_running" not in st.session_state:
    st.session_state.live_running = False
if "refresh_sec" not in st.session_state:
    st.session_state.refresh_sec = 1.0

T_CUR = UI_TEXT[st.session_state.lang]
sim: MotorSimulator = st.session_state.sim
hist: list = st.session_state.hist

# ---------------------------------------------------------------- sidebar (static controls; no live-tick churn)
with st.sidebar:
    st.markdown("## NIDAM")
    st.caption("Industrial Predictive Maintenance · AI4I 2020")
    st.divider()

    selected_lang = st.radio(
        T_CUR["lang_label"],
        ["EN", "FR"],
        index=0 if st.session_state.lang == "EN" else 1,
        horizontal=True,
        key="lang_radio",
    )
    st.session_state.lang = selected_lang
    T = UI_TEXT[selected_lang]

    scenario_map = T["scenarios"]
    scenario_labels = list(scenario_map.values())
    scenario_label = st.radio(T["scenario_label"], scenario_labels, key="scenario_radio")
    scenario = next(k for k, v in scenario_map.items() if v == scenario_label)
    unit_type = st.selectbox(T["class_label"], ["L", "M", "H"], index=1, key="class_select")

    manual: dict = {}
    if scenario == "manual":
        st.markdown(f"**{T['manual_title']}**")
        for f in NUMERIC:
            lo, hi = LIMITS[f]
            integer = f in ("Rotational speed [rpm]", "Tool wear [min]")
            cast = int if integer else float
            manual[f] = st.slider(
                f,
                cast(lo),
                cast(hi),
                cast(RANGES[f]["p50"]),
                step=1 if integer else 0.1,
                key=f"manual_{f}",
            )

    st.divider()
    advance_clicked = st.button(T["advance"], key="btn_advance")
    live_toggle = st.toggle(T["live"], value=st.session_state.live_running, key="toggle_live")
    st.session_state.live_running = live_toggle
    refresh_val = st.slider(
        T["interval"],
        min_value=0.5,
        max_value=4.0,
        value=float(st.session_state.refresh_sec),
        step=0.25,
        disabled=not st.session_state.live_running,
        key="slider_interval",
    )
    st.session_state.refresh_sec = float(refresh_val)
    reset_clicked = st.button(T["reset"], key="btn_reset")

sim.set_scenario(scenario)
sim.unit_type = unit_type


def tick() -> None:
    row = sim.manual_row(manual, advance=True) if scenario == "manual" else sim.step()
    prob = float(predict_proba(bundle, pd.DataFrame([row]))[0])
    hist.append({**row, "Step": len(hist) + 1, "Scenario": scenario_label, "Risk": prob})


def current() -> tuple[dict, float]:
    if scenario == "manual":
        row = sim.manual_row(manual, advance=False)
        return row, float(predict_proba(bundle, pd.DataFrame([row]))[0])
    last = hist[-1]
    return {c: last[c] for c in COLUMNS}, last["Risk"]


if reset_clicked:
    hist.clear()
    sim.udi = 0
    tick()
elif advance_clicked:
    tick()
elif not hist and not st.session_state.live_running:
    tick()


# ---------------------------------------------------------------- charts with explicit Y bounds
def style_fig(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=16, r=16, t=30, b=16),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="IBM Plex Sans, sans-serif", color=INK, size=12),
        legend=dict(orientation="h", y=1.12, x=0),
        uirevision="nidam-stable-ui",
    )
    fig.update_xaxes(gridcolor="#E5E7EB", linecolor=HAIR, zeroline=False)
    fig.update_yaxes(gridcolor="#E5E7EB", linecolor=HAIR, zeroline=False)
    return fig


def gauge_fig(prob: float, status: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(prob * 100, 1),
            number={"suffix": "%", "font": {"size": 32, "family": "IBM Plex Mono", "color": INK}},
            gauge={
                "axis": {"range": [0, 100], "tickvals": [0, 50, 100], "tickwidth": 1, "tickcolor": MUTED},
                "bar": {"color": STATUS_COLORS[status], "thickness": 0.28},
                "bgcolor": "#F3F4F6",
                "borderwidth": 1,
                "bordercolor": HAIR,
                "steps": [
                    {"range": [0, THR * 50], "color": "#ECFDF5"},
                    {"range": [THR * 50, THR * 100], "color": "#FEF3C7"},
                    {"range": [THR * 100, 100], "color": "#FEE2E2"},
                ],
                "threshold": {
                    "line": {"color": INK, "width": 3},
                    "thickness": 0.8,
                    "value": THR * 100,
                },
            },
        )
    )
    fig.update_layout(
        height=215,
        margin=dict(l=30, r=30, t=22, b=12),
        paper_bgcolor="#FFFFFF",
        font=dict(family="IBM Plex Sans, sans-serif", color=INK),
        uirevision="nidam-gauge-ui",
    )
    return fig


def risk_fig(h: pd.DataFrame) -> go.Figure:
    colors = [STATUS_COLORS[status_for(p, THR)] for p in h["Risk"]]
    upper_y = float(np.clip(max(100.0, h["Risk"].max() * 110.0), 100.0, 100.0))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=h["Step"],
            y=h["Risk"] * 100,
            mode="lines+markers",
            name=T["risk_y"],
            line=dict(color=SLATE, width=2.5),
            marker=dict(color=colors, size=8),
            hovertemplate=f"{T['step_x']} %{{x}}<br>%{{y:.1f}}%<extra></extra>",
        )
    )
    fig.add_hline(
        y=THR * 100,
        line=dict(color=STATUS_COLORS["Alert"], width=1.5, dash="dash"),
        annotation_text=T["alert_line"].format(thr=THR * 100),
        annotation_position="top left",
    )
    fig.add_hline(
        y=THR * 50,
        line=dict(color=STATUS_COLORS["Watch"], width=1.2, dash="dot"),
        annotation_text=T["watch_line"].format(watch=THR * 50),
        annotation_position="top left",
    )
    fig.update_yaxes(title=T["risk_y"], range=[0, upper_y], fixedrange=False)
    fig.update_xaxes(title=T["step_x"], dtick=max(1, len(h) // 12))
    return style_fig(fig, 305)


def trends_fig(h: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=len(NUMERIC),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=NUMERIC,
    )
    for i, f in enumerate(NUMERIC, start=1):
        lo_lim, hi_lim = LIMITS[f]
        pad = (hi_lim - lo_lim) * 0.04
        y_min = lo_lim - pad
        y_max = hi_lim + pad

        fig.add_hrect(
            y0=RANGES[f]["p01"],
            y1=RANGES[f]["p99"],
            fillcolor="#F3F4F6",
            opacity=0.85,
            line_width=0,
            row=i,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=h["Step"],
                y=h[f],
                mode="lines",
                line=dict(color="#1E3A8A", width=2),
                showlegend=False,
                hovertemplate=f"{f}: %{{y}}<extra>{T['step_x']} %{{x}}</extra>",
            ),
            row=i,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=h["Step"].iloc[-1:],
                y=h[f].iloc[-1:],
                mode="markers",
                marker=dict(color=INK, size=8),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=i,
            col=1,
        )
        fig.update_yaxes(range=[y_min, y_max], row=i, col=1)

    fig.update_annotations(font=dict(size=12, color=MUTED), xanchor="left", x=0)
    fig.update_xaxes(title=T["step_x"], row=len(NUMERIC), col=1)
    return style_fig(fig, 630)


def position_fig(row: dict, status: str) -> go.Figure:
    fig = go.Figure()
    for i, f in enumerate(NUMERIC):
        rg = RANGES[f]
        span = max(rg["p99"] - rg["p01"], 1e-6)
        norm = lambda v: (v - rg["p01"]) / span
        fig.add_shape(type="rect", x0=0, x1=1, y0=i - 0.14, y1=i + 0.14, fillcolor="#E5E7EB", line_width=0)
        fig.add_shape(type="rect", x0=norm(rg["p25"]), x1=norm(rg["p75"]), y0=i - 0.14, y1=i + 0.14, fillcolor="#9CA3AF", line_width=0)
        x = float(np.clip(norm(row[f]), -0.15, 1.15))
        fig.add_trace(
            go.Scatter(
                x=[x],
                y=[i],
                mode="markers+text",
                text=[f"{row[f]:g}"],
                textposition="top center",
                marker=dict(symbol="diamond", size=13, color=STATUS_COLORS[status]),
                showlegend=False,
                hovertemplate=f"{f}: {row[f]:g}<extra></extra>",
            )
        )
    fig.update_yaxes(tickvals=list(range(len(NUMERIC))), ticktext=NUMERIC, autorange="reversed", showgrid=False)
    fig.update_xaxes(range=[-0.2, 1.2], tickvals=[0, 0.5, 1], ticktext=["P01", "Median", "P99"], showgrid=False)
    return style_fig(fig, 330)


# ---------------------------------------------------------------- isolated fragment for smooth live updates
@st.fragment(run_every=st.session_state.refresh_sec if st.session_state.live_running else None)
def console_fragment() -> None:
    if st.session_state.live_running:
        tick()

    row, prob = current()
    status = status_for(prob, THR)
    color = STATUS_COLORS[status]
    badge_text = T["status_badge"][status]
    step_txt = f"{T['step_prefix']}{hist[-1]['Step']}" if hist else T["manual_preview"]

    st.markdown(
        f"""
        <div class="topbar">
            <div>
                <div class="topbar-title">{T['title']}</div>
                <div class="topbar-sub">{T['subtitle']}</div>
            </div>
            <div class="unit-badge">
                {T['unit_label']}: <b>{row['Product ID']}</b> · {T['class_short']}: <b>{row['Type']}</b><br>
                {T['mode_label']}: <b>{scenario_label.upper()}</b> · {step_txt}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    kpi_cols = st.columns(5, gap="small")
    for col, (short_name, col_name, unit) in zip(kpi_cols, T["sensors"]):
        med = RANGES[col_name]["p50"]
        col.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{short_name}</div>
                <div class="kpi-val">{row[col_name]} <span class="kpi-unit">{unit}</span></div>
                <div class="kpi-ref">{T['baseline_med']}: {med:g} {unit}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    c_gauge, c_status, c_recs = st.columns([2, 2, 3], gap="medium")
    with c_gauge:
        st.plotly_chart(gauge_fig(prob, status), use_container_width=True, key="chart_gauge")
    with c_status:
        st.markdown(
            f"""
            <div class="panel status-panel" style="--accent:{color}">
                <div class="status-pill">{badge_text}</div>
                <div class="status-big">{prob*100:.1f}%</div>
                <div class="status-meta">
                    {T['threshold_info'].format(thr=THR*100, watch=THR*50)}<br>
                    {T['pred_label'].format(pred=int(prob >= THR))}
                </div>
                <div class="track">
                    <div class="fill" style="width:{min(prob,1)*100:.1f}%"></div>
                    <div class="tick" style="left:{THR*100:.1f}%"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_recs:
        items = "".join(
            f'<div class="rec"><span class="rec-tag">{p}</span><span>{txt}</span></div>'
            for p, txt in recommendations(row, prob, THR, RANGES)
        )
        st.markdown(f'<div class="panel"><h4>{T["recs_title"]}</h4>{items}</div>', unsafe_allow_html=True)

    st.write("")
    t1, t2, t3 = st.tabs(T["tabs"])
    h = pd.DataFrame(hist[-120:])

    with t1:
        if h.empty:
            st.info(T["need_steps"])
        else:
            st.markdown(f"**{T['risk_title']}**")
            st.plotly_chart(risk_fig(h), use_container_width=True, key="chart_risk")
            c1, c2 = st.columns([3, 2], gap="large")
            with c1:
                st.markdown(f"**{T['trends_title']}**")
                st.plotly_chart(trends_fig(h), use_container_width=True, key="chart_trends")
            with c2:
                st.markdown(f"**{T['pos_title']}**")
                st.plotly_chart(position_fig(row, status), use_container_width=True, key="chart_pos")

    with t2:
        rec = pd.DataFrame([row])
        rec["Failure probability"] = round(prob, 3)
        rec["Machine failure (pred)"] = int(prob >= THR)
        rec["Status"] = status
        st.markdown(f"**{T['latest_pkt']}**")
        st.dataframe(rec, hide_index=True, use_container_width=True)
        st.markdown(f"**{T['rules_title']}**")
        rules = pd.DataFrame(reference_rules(row))
        rules["triggered"] = rules["triggered"].map({True: "Triggered", False: "OK"})
        st.dataframe(
            rules.rename(columns={"code": "Code", "name": "Failure mode", "triggered": "State", "detail": "Condition"}),
            hide_index=True,
            use_container_width=True,
        )
        if hist:
            full = pd.DataFrame(hist)
            st.markdown(f"**{T['history_title']}**")
            st.dataframe(full.iloc[::-1], hide_index=True, use_container_width=True)
            st.download_button(T["export_csv"], full.to_csv(index=False), "nidam_history.csv", "text/csv", key="dl_csv")

    with t3:
        m, tuned = bundle["metrics"], bundle["metrics"]["tuned"]
        st.markdown(
            T["model_summary"].format(n_train=m["n_train"], n_test=m["n_test"], thr=tuned["threshold"]),
            unsafe_allow_html=True,
        )
        cols = st.columns(5)
        for c, (name, val) in zip(
            cols,
            [
                ("Precision", tuned["precision"]),
                ("Recall", tuned["recall"]),
                ("F1-score", tuned["f1"]),
                ("ROC-AUC", m["roc_auc"]),
                ("PR-AUC", m["pr_auc"]),
            ],
        ):
            c.markdown(f'<div class="stat"><div class="n">{val:.2f}</div><div class="l">{name}</div></div>', unsafe_allow_html=True)
        st.write("")
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown(f"**{T['cm_title']}**")
            cm = tuned["confusion_matrix"]
            fig = go.Figure(
                go.Heatmap(
                    z=cm,
                    x=["Predicted Normal", "Predicted Failure"],
                    y=["Actual Normal", "Actual Failure"],
                    text=cm,
                    texttemplate="%{text}",
                    colorscale=[[0, "#F3F4F6"], [1, "#334155"]],
                    showscale=False,
                    xgap=3,
                    ygap=3,
                )
            )
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(style_fig(fig, 300), use_container_width=True, key="chart_cm")
        with b:
            st.markdown(f"**{T['fi_title']}**")
            imp = pd.Series(bundle["importances"]).sort_values()
            fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#1E3A8A"))
            st.plotly_chart(style_fig(fig, 300), use_container_width=True, key="chart_fi")


console_fragment()