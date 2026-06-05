"""
GeoDry — Página 3: Previsão & Risco
--------------------------------------
Fecha a narrativa:
  dados climáticos → modelo Ridge → NDVI previsto → risco de seca → decisão preventiva

Layout (sem scroll):
  ┌─────────────────────────────────────────────────┐
  │  [KPI: NDVI Previsto] [KPI: vs. Média] [KPI: RISCO] │
  ├──────────────────────────┬──────────────────────┤
  │  Real vs. Previsto (48m) │   Gauge de Risco     │
  ├──────────────────────────┴──────────────────────┤
  │  Insight card                                   │
  ├─────────────────────────────────────────────────┤
  │  ▶ Detalhes do Modelo (expander)                │
  └─────────────────────────────────────────────────┘
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ─────────────────────────────────────────────────────────────────────────────
# Config — deve ser a primeira chamada Streamlit
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GeoDry · Previsão & Risco",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Paleta & constantes
# ─────────────────────────────────────────────────────────────────────────────
C = {
    "bg":       "#0D1117",
    "surface":  "#161B22",
    "border":   "#21262D",
    "text":     "#E6EDF3",
    "muted":    "#8B949E",
    "accent":   "#3FB950",   # verde NDVI
    "blue":     "#58A6FF",
    "warn":     "#D29922",
    "danger":   "#F85149",
    "critical": "#F85149",
    "alert":    "#D29922",
    "caution":  "#E3B341",
    "normal":   "#3FB950",
}

FONT = "IBM Plex Mono"

# Limiares de risco — calibrados contra distribuição histórica de Petrolina
# p10 = 0.200 · p25 = 0.216 · p50 = 0.246
RISK_THRESHOLDS = {
    "Crítico":  (0.000, 0.200),   # < p10  — seca extrema (2017–2019)
    "Alerta":   (0.200, 0.220),   # p10–p25 — seca severa
    "Atenção":  (0.220, 0.245),   # p25–p50 — abaixo da mediana
    "Normal":   (0.245, 9.999),   # ≥ p50  — vegetação saudável
}

RISK_COLORS = {
    "Crítico": C["critical"],
    "Alerta":  C["alert"],
    "Atenção": C["caution"],
    "Normal":  C["normal"],
}

RISK_ICONS = {
    "Crítico": "🔴",
    "Alerta":  "🟠",
    "Atenção": "🟡",
    "Normal":  "🟢",
}

FEATURES = [
    "precip_acum3", "precip_acum4", "precip_lag1", "anomalia_precip_3m",
    "umidade_solo", "umidade_solo_lag1", "umidade_lag1",
    "temperatura_max", "mes_seno", "mes_cosseno",
]
TARGET = "ndvi_medio"
TRAIN_CUTOFF = "2020-12-31"

PLOTLY_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family=FONT, color=C["text"], size=11),
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
def inject_css():
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

    html, body, [data-testid="stAppViewContainer"] {{
        background-color: {C["bg"]};
        color: {C["text"]};
        font-family: 'IBM Plex Sans', sans-serif;
    }}
    [data-testid="stSidebar"] {{
        background-color: {C["surface"]};
        border-right: 1px solid {C["border"]};
    }}

    /* KPI card */
    .kpi-card {{
        background: {C["surface"]};
        border: 1px solid {C["border"]};
        border-radius: 8px;
        padding: 14px 18px;
        min-height: 80px;
    }}
    .kpi-label {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 10px;
        letter-spacing: 0.10em;
        text-transform: uppercase;
        color: {C["muted"]};
        margin-bottom: 4px;
    }}
    .kpi-value {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 26px;
        font-weight: 600;
        line-height: 1.1;
        color: {C["text"]};
    }}
    .kpi-sub {{
        font-family: 'IBM Plex Sans', sans-serif;
        font-size: 11px;
        color: {C["muted"]};
        margin-top: 3px;
    }}

    /* Risk badge */
    .risk-badge {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 22px;
        font-weight: 600;
        padding: 6px 0 0 0;
        letter-spacing: -0.01em;
    }}

    /* Insight card */
    .insight-card {{
        background: {C["surface"]};
        border: 1px solid {C["border"]};
        border-left: 3px solid {C["blue"]};
        border-radius: 6px;
        padding: 12px 16px;
        margin-top: 2px;
        font-family: 'IBM Plex Sans', sans-serif;
        font-size: 13px;
        color: {C["muted"]};
        line-height: 1.55;
    }}
    .insight-card strong {{ color: {C["text"]}; }}

    /* Section label */
    .section-label {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 10px;
        letter-spacing: 0.12em;
        color: {C["muted"]};
        text-transform: uppercase;
        margin-bottom: 4px;
    }}

    /* Page title */
    .page-title {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 20px;
        font-weight: 600;
        color: {C["text"]};
        letter-spacing: -0.02em;
        margin-bottom: 2px;
    }}
    .page-subtitle {{
        font-family: 'IBM Plex Sans', sans-serif;
        font-size: 13px;
        color: {C["muted"]};
        margin-bottom: 14px;
    }}

    /* Expander */
    [data-testid="stExpander"] {{
        background: {C["surface"]};
        border: 1px solid {C["border"]};
        border-radius: 6px;
        margin-top: 8px;
    }}
    [data-testid="stExpander"] summary {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        color: {C["muted"]};
    }}

    /* Metric row inside expander */
    .metric-row {{
        display: flex;
        gap: 24px;
        flex-wrap: wrap;
        margin-top: 6px;
    }}
    .metric-item {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 12px;
        color: {C["muted"]};
    }}
    .metric-item span {{
        color: {C["text"]};
        font-weight: 600;
    }}

    [data-testid="stHeader"] {{ background: transparent; }}
    hr {{ border-color: {C["border"]}; margin: 8px 0; }}
    </style>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Data & model
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_and_model():
    # O dashboard usa o dataset final de Machine Learning.
    # Esse arquivo já contém as features criadas no Bloco 5.
    df = pd.read_csv("data/geodry_dataset_ml_final.csv")
    df["data"] = pd.to_datetime(df["data"])
    df = df.sort_values("data").reset_index(drop=True)

    # Validação simples para evitar erro silencioso caso o CSV errado seja usado.
    colunas_necessarias = FEATURES + [TARGET, "data"]
    colunas_faltantes = [col for col in colunas_necessarias if col not in df.columns]

    if colunas_faltantes:
        st.error(
            "O arquivo geodry_dataset_ml_final.csv não possui as colunas esperadas: "
            + ", ".join(colunas_faltantes)
        )
        st.stop()

    # Remover linhas sem valores nas features/target, preservando a ordem temporal.
    df_clean = df.dropna(subset=FEATURES + [TARGET]).copy()

    train = df_clean[df_clean["data"] <= TRAIN_CUTOFF].copy()
    test = df_clean[df_clean["data"] > TRAIN_CUTOFF].copy()

    if train.empty or test.empty:
        st.error("Não foi possível separar treino e teste. Verifique a coluna 'data'.")
        st.stop()

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[FEATURES])
    X_test = scaler.transform(test[FEATURES])

    model = Ridge(alpha=1.0)
    model.fit(X_train, train[TARGET])

    y_pred = model.predict(X_test)
    y_true = test[TARGET].values

    metrics = {
        "r2": r2_score(y_true, y_pred),
        "rmse": mean_squared_error(y_true, y_pred) ** 0.5,
        "mae": mean_absolute_error(y_true, y_pred),
    }

    results = test[["data", TARGET]].copy().reset_index(drop=True)
    results["ndvi_previsto"] = y_pred
    results["residuo"] = y_true - y_pred
    results["risco"] = results["ndvi_previsto"].apply(classify_risk)

    # Média histórica de NDVI usando apenas o período de treino.
    ndvi_hist_mean = train[TARGET].mean()

    return results, metrics, ndvi_hist_mean, model, scaler


def classify_risk(ndvi: float) -> str:
    for label, (lo, hi) in RISK_THRESHOLDS.items():
        if lo <= ndvi < hi:
            return label
    return "Normal"


# ─────────────────────────────────────────────────────────────────────────────
# Charts
# ─────────────────────────────────────────────────────────────────────────────
def chart_real_vs_predicted(results: pd.DataFrame) -> go.Figure:
    """Linha dupla: NDVI real vs. previsto no período de teste."""

    # Faixas de risco como fundo
    risk_bands = [
        (0.000, 0.200, "rgba(248,81,73,0.08)",  "Crítico"),
        (0.200, 0.220, "rgba(210,153,34,0.10)", "Alerta"),
        (0.220, 0.245, "rgba(227,179,65,0.08)", "Atenção"),
    ]

    fig = go.Figure()

    y_min = min(results[TARGET].min(), results["ndvi_previsto"].min()) - 0.005
    y_max = max(results[TARGET].max(), results["ndvi_previsto"].max()) + 0.010

    for lo, hi, fill, label in risk_bands:
        if hi > y_min:
            fig.add_hrect(
                y0=lo, y1=min(hi, y_max),
                fillcolor=fill, line_width=0,
                annotation_text=label if lo > y_min else "",
                annotation_position="right",
                annotation_font=dict(size=9, color=C["muted"], family=FONT),
            )

    # Erro de previsão (área entre as linhas)
    fig.add_trace(go.Scatter(
        x=pd.concat([results["data"], results["data"].iloc[::-1]]),
        y=pd.concat([results["ndvi_previsto"], results[TARGET].iloc[::-1]]),
        fill="toself",
        fillcolor="rgba(88,166,255,0.07)",
        line=dict(width=0),
        showlegend=False,
        hoverinfo="skip",
    ))

    # NDVI real
    fig.add_trace(go.Scatter(
        x=results["data"],
        y=results[TARGET],
        mode="lines+markers",
        name="NDVI Real",
        line=dict(color=C["accent"], width=2),
        marker=dict(size=4, color=C["accent"]),
        hovertemplate="<b>%{x|%b %Y}</b><br>Real: %{y:.4f}<extra></extra>",
    ))

    # NDVI previsto
    fig.add_trace(go.Scatter(
        x=results["data"],
        y=results["ndvi_previsto"],
        mode="lines+markers",
        name="NDVI Previsto",
        line=dict(color=C["blue"], width=2, dash="dot"),
        marker=dict(size=4, color=C["blue"]),
        hovertemplate="<b>%{x|%b %Y}</b><br>Previsto: %{y:.4f}<extra></extra>",
    ))

    fig.update_layout(
        **PLOTLY_BASE,
        title=dict(
            text="NDVI Real vs. Previsto · Período de Teste (2021–2024)",
            font=dict(family=FONT, size=13, color=C["text"]),
            x=0, xanchor="left",
        ),
        height=310,
        legend=dict(
            orientation="h", x=0, y=-0.14,
            font=dict(size=10, color=C["muted"]),
            bgcolor="rgba(0,0,0,0)",
        ),
        yaxis=dict(
            gridcolor=C["border"],
            linecolor=C["border"],
            tickfont=dict(color=C["muted"], size=10),
            range=[y_min, y_max],
            tickformat=".3f",
            title=dict(text="NDVI", font=dict(size=10, color=C["muted"])),
        ),
        xaxis=dict(
            gridcolor=C["border"],
            linecolor=C["border"],
            tickfont=dict(color=C["muted"], size=10),
        ),
    )
    return fig


def chart_risk_gauge(ndvi_value: float, risk_label: str) -> go.Figure:
    """Gauge de risco com propriedades compatíveis com Plotly."""

    risk_color = RISK_COLORS[risk_label]

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=round(ndvi_value, 4),
        number=dict(
            font=dict(family=FONT, size=32, color=C["text"]),
            valueformat=".4f",
        ),
        delta=dict(
            reference=0.245,
            valueformat=".4f",
            font=dict(family=FONT, size=13),
            decreasing=dict(color=C["danger"]),
            increasing=dict(color=C["normal"]),
        ),
        gauge=dict(
            axis=dict(
                range=[0.170, 0.410],
                tickvals=[0.170, 0.200, 0.220, 0.245, 0.310, 0.410],
                ticktext=["0.17", "0.20", "0.22", "0.25", "0.31", "0.41"],
                tickfont=dict(color=C["muted"], size=9, family=FONT),
                tickcolor=C["border"],
            ),
            bar=dict(color=risk_color, thickness=0.22),
            bgcolor="rgba(0,0,0,0)",
            bordercolor=C["border"],
            steps=[
                dict(range=[0.170, 0.200], color="rgba(248,81,73,0.18)"),
                dict(range=[0.200, 0.220], color="rgba(210,153,34,0.15)"),
                dict(range=[0.220, 0.245], color="rgba(227,179,65,0.12)"),
                dict(range=[0.245, 0.410], color="rgba(63,185,80,0.10)"),
            ],
            threshold=dict(
                line=dict(color=C["text"], width=2),
                thickness=0.75,
                value=ndvi_value,
            ),
        ),
        title=dict(
            text=f"<b style='font-size:14px'>{risk_label}</b><br>"
                 f"<span style='font-size:11px;color:{C['muted']}'>NDVI Previsto</span>",
            font=dict(family=FONT, color=risk_color, size=14),
        ),
    ))

    fig.update_layout(
        **PLOTLY_BASE,
        height=310,
        margin=dict(l=20, r=20, t=40, b=10),
    )

    return fig

def chart_risk_timeline(results: pd.DataFrame) -> go.Figure:
    """Mini-gráfico de barras com evolução do risco no período de teste."""
    risk_order  = ["Normal", "Atenção", "Alerta", "Crítico"]
    risk_scores = {"Normal": 1, "Atenção": 2, "Alerta": 3, "Crítico": 4}

    results = results.copy()
    results["score"] = results["risco"].map(risk_scores)
    colors = [RISK_COLORS[r] for r in results["risco"]]

    fig = go.Figure(go.Bar(
        x=results["data"],
        y=results["score"],
        marker_color=colors,
        text=results["risco"],
        textposition="inside",
        textfont=dict(size=8, family=FONT, color="white"),
        hovertemplate="<b>%{x|%b %Y}</b><br>Risco: %{text}<extra></extra>",
    ))

    fig.update_layout(
        **PLOTLY_BASE,
        title=dict(
            text="Evolução do Risco Classificado · 2021–2024",
            font=dict(family=FONT, size=12, color=C["text"]),
            x=0, xanchor="left",
        ),
        height=160,
        margin=dict(l=8, r=8, t=30, b=8),
        xaxis=dict(
            gridcolor=C["border"], linecolor=C["border"],
            tickfont=dict(color=C["muted"], size=9),
        ),
        yaxis=dict(
            tickvals=[1, 2, 3, 4],
            ticktext=["Normal", "Atenção", "Alerta", "Crítico"],
            tickfont=dict(color=C["muted"], size=9, family=FONT),
            gridcolor=C["border"],
            linecolor=C["border"],
        ),
        bargap=0.15,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def delta_arrow(val: float) -> str:
    return "▲" if val > 0 else "▼"


def generate_insight(results: pd.DataFrame, ndvi_last: float,
                     risk_last: str, ndvi_hist_mean: float) -> str:
    total    = len(results)
    risco_ct = results["risco"].value_counts()
    n_alert  = risco_ct.get("Alerta", 0) + risco_ct.get("Crítico", 0)
    pct_risk = n_alert / total * 100

    delta_hist = ((ndvi_last - ndvi_hist_mean) / ndvi_hist_mean) * 100
    direction  = "abaixo" if delta_hist < 0 else "acima"
    verb       = "queda" if delta_hist < 0 else "recuperação"

    action_map = {
        "Crítico": (
            "O risco é <strong>Crítico</strong>. "
            "Recomenda-se acionamento imediato de protocolos de emergência hídrica "
            "e antecipação de irrigação suplementar."
        ),
        "Alerta": (
            "O risco está em <strong>Alerta</strong>. "
            "Recomenda-se monitoramento intensivo e preparação para manejo preventivo "
            "de recursos hídricos."
        ),
        "Atenção": (
            "O risco está em <strong>Atenção</strong>. "
            "Condição abaixo da mediana histórica — acompanhe a precipitação "
            "das próximas semanas para confirmar tendência."
        ),
        "Normal": (
            "O risco está <strong>Normal</strong>. "
            "Vegetação dentro do padrão histórico esperado para o período."
        ),
    }

    return (
        f"📌 <strong>Insight final:</strong> "
        f"O modelo Ridge prevê NDVI de <strong>{ndvi_last:.4f}</strong> para o último período "
        f"analisado, {abs(delta_hist):.1f}% {direction} da média histórica de treino "
        f"(<strong>{ndvi_hist_mean:.4f}</strong>). "
        f"No período de teste (2021–2024), <strong>{pct_risk:.0f}%</strong> dos meses foram "
        f"classificados em Alerta ou Crítico, refletindo o ciclo de seca da região. "
        f"{action_map[risk_last]}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    inject_css()

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(
            f'<div style="font-family:\'IBM Plex Mono\',monospace;font-size:18px;'
            f'font-weight:600;color:{C["accent"]};letter-spacing:-0.02em;margin-bottom:20px;">'
            f'GEO<span style="color:{C["text"]}">DRY</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="section-label">Navegação</div>', unsafe_allow_html=True)
        st.write("🌍 Situação Atual")
        st.write("🌧️ Análise Climática")
        st.write("📡 **Previsão & Risco**")

        st.divider()

        # Legenda de risco
        st.markdown('<div class="section-label">Níveis de Risco</div>', unsafe_allow_html=True)
        for label, (lo, hi) in RISK_THRESHOLDS.items():
            hi_str = f"{hi:.3f}" if hi < 9 else "—"
            st.markdown(
                f'<div style="font-family:\'IBM Plex Mono\',monospace;font-size:11px;'
                f'color:{RISK_COLORS[label]};margin:3px 0;">'
                f'{RISK_ICONS[label]} {label} &nbsp; '
                f'<span style="color:{C["muted"]}">NDVI {lo:.3f}–{hi_str}</span></div>',
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown(
            f'<div style="font-size:11px;color:{C["muted"]};'
            f'font-family:\'IBM Plex Mono\',monospace;">'
            f'Modelo: Ridge Regression<br>'
            f'Treino: 2000–2020<br>'
            f'Teste: 2021–2024<br>'
            f'Petrolina · PE · Brasil</div>',
            unsafe_allow_html=True,
        )

    # ── Load ─────────────────────────────────────────────────────────────────
    results, metrics, ndvi_hist_mean, model, scaler = load_and_model()

    latest        = results.iloc[-1]
    ndvi_last     = latest["ndvi_previsto"]
    risk_last     = latest["risco"]
    risk_color    = RISK_COLORS[risk_last]
    delta_vs_hist = ndvi_last - ndvi_hist_mean
    delta_pct     = delta_vs_hist / ndvi_hist_mean * 100

    # ── Título ────────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="page-title">Validação Preditiva GeoDry · Risco de Seca</div>'
        '<div class="page-subtitle">'
        'Validação histórica do modelo Ridge — Petrolina, PE · período de teste 2021–2024'
        '</div>',
        unsafe_allow_html=True,
    )

    # ── KPIs ─────────────────────────────────────────────────────────────────
    k1, k2, k3 = st.columns(3)

    with k1:
        st.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">NDVI Previsto</div>'
            f'<div class="kpi-value">{ndvi_last:.4f}</div>'
            f'<div class="kpi-sub">Último período de teste</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with k2:
        arrow  = delta_arrow(delta_pct)
        color  = C["normal"] if delta_pct >= 0 else C["danger"]
        st.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">vs. Média Histórica</div>'
            f'<div class="kpi-value" style="color:{color};">'
            f'{arrow} {abs(delta_pct):.1f}%</div>'
            f'<div class="kpi-sub">Referência treino: {ndvi_hist_mean:.4f}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with k3:
        st.markdown(
            f'<div class="kpi-card" style="border-left:3px solid {risk_color};">'
            f'<div class="kpi-label">Nível de Risco</div>'
            f'<div class="risk-badge" style="color:{risk_color};">'
            f'{RISK_ICONS[risk_last]} {risk_last}</div>'
            f'<div class="kpi-sub">Baseado no NDVI previsto</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    # ── Gráficos ──────────────────────────────────────────────────────────────
    col_main, col_gauge = st.columns([1.55, 0.85])

    with col_main:
        fig_rvp = chart_real_vs_predicted(results)
        st.plotly_chart(fig_rvp, use_container_width=True, config={"displayModeBar": False})

    with col_gauge:
        fig_gauge = chart_risk_gauge(ndvi_last, risk_last)
        st.plotly_chart(fig_gauge, use_container_width=True, config={"displayModeBar": False})

    # ── Timeline de risco (compacta) ──────────────────────────────────────────
    fig_timeline = chart_risk_timeline(results)
    st.plotly_chart(fig_timeline, use_container_width=True, config={"displayModeBar": False})

    # ── Insight ───────────────────────────────────────────────────────────────
    insight_text = generate_insight(results, ndvi_last, risk_last, ndvi_hist_mean)
    st.markdown(f'<div class="insight-card">{insight_text}</div>', unsafe_allow_html=True)

    # ── Expander técnico ──────────────────────────────────────────────────────
    with st.expander("📊 Detalhes Técnicos do Modelo"):
        st.markdown(
            f'<div class="metric-row">'
            f'<div class="metric-item">Algoritmo: <span>Ridge Regression</span></div>'
            f'<div class="metric-item">Conjunto: <span>B (features de lag + sazonalidade)</span></div>'
            f'<div class="metric-item">Alpha: <span>1.0</span></div>'
            f'<div class="metric-item">R²: <span>{metrics["r2"]:.4f}</span></div>'
            f'<div class="metric-item">RMSE: <span>{metrics["rmse"]:.5f}</span></div>'
            f'<div class="metric-item">MAE: <span>{metrics["mae"]:.5f}</span></div>'
            f'<div class="metric-item">Treino: <span>2000–2020</span></div>'
            f'<div class="metric-item">Teste: <span>2021–2024 (48 meses)</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div style="margin-top:10px;font-family:\'IBM Plex Mono\',monospace;'
            f'font-size:11px;color:{C["muted"]};">'
            f'<strong style="color:{C["text"]}">Features:</strong> '
            + " · ".join(FEATURES) +
            f'<br><strong style="color:{C["text"]}">Target:</strong> ndvi_medio'
            f'<br><strong style="color:{C["text"]}">Limiares de risco:</strong> '
            f'Crítico &lt; 0.200 · Alerta 0.200–0.220 · Atenção 0.220–0.245 · Normal ≥ 0.245 '
            f'(calibrados contra p10/p25/p50 histórico 2000–2024)</div>',
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
