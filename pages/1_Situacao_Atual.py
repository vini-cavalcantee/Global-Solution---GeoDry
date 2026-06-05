"""
GeoDry — Página 1: Situação Atual
------------------------------------
Tela de abertura do dashboard.
Responde em segundos:
  · Qual é a situação atual da vegetação em Petrolina?
  · Existe risco de seca?
  · Como o momento atual se compara ao histórico?

Layout (sem scroll — otimizado para PPT/PDF):
  ┌─────────────────────────────────────────────────┐
  │  HEADER: GeoDry · Petrolina-PE · status badge   │
  ├──────────────┬──────────────────────────────────┤
  │  KPI block   │  KPI: RISCO (card destacado)     │
  │  (3 cards)   │                                  │
  ├──────────────┴──────────────────────────────────┤
  │  Série anual NDVI │ Sparkline 24 meses           │
  ├───────────────────┴─────────────────────────────┤
  │  Insight executivo                               │
  └─────────────────────────────────────────────────┘
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# ─────────────────────────────────────────────────────────────────────────────
# Config — DEVE ser a primeira chamada Streamlit
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GeoDry · Situação Atual",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Paleta
# ─────────────────────────────────────────────────────────────────────────────
C = {
    "bg":      "#0D1117",
    "surface": "#161B22",
    "border":  "#21262D",
    "text":    "#E6EDF3",
    "muted":   "#8B949E",
    "accent":  "#3FB950",   # verde NDVI
    "blue":    "#58A6FF",
    "warn":    "#D29922",
    "danger":  "#F85149",
}
FONT = "IBM Plex Mono"

# Limiares de risco — consistentes com Página 3
# Calibrados contra distribuição histórica de Petrolina (2000–2024)
# p10=0.200 · p25=0.216 · p50=0.246
RISK = {
    "Crítico": {"range": (0.000, 0.200), "color": "#F85149", "icon": "🔴",
                "desc": "Seca extrema — vegetação severamente comprometida"},
    "Alerta":  {"range": (0.200, 0.220), "color": "#D29922", "icon": "🟠",
                "desc": "Seca severa — abaixo do percentil 25 histórico"},
    "Atenção": {"range": (0.220, 0.245), "color": "#E3B341", "icon": "🟡",
                "desc": "Abaixo da mediana — monitoramento necessário"},
    "Normal":  {"range": (0.245, 9.999), "color": "#3FB950", "icon": "🟢",
                "desc": "Vegetação dentro do padrão histórico esperado"},
}

DROUGHT_YEARS = [2012, 2013, 2015, 2016, 2017, 2018, 2019]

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
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

    html, body, [data-testid="stAppViewContainer"] {{
        background-color: {C["bg"]};
        color: {C["text"]};
        font-family: 'IBM Plex Sans', sans-serif;
    }}
    [data-testid="stSidebar"] {{
        background-color: {C["surface"]};
        border-right: 1px solid {C["border"]};
    }}
    [data-testid="stHeader"] {{ background: transparent; }}

    /* ── Header strip ───────────────────────────────────── */
    .geo-header {{
        display: flex;
        align-items: baseline;
        gap: 14px;
        margin-bottom: 14px;
    }}
    .geo-wordmark {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 28px;
        font-weight: 600;
        letter-spacing: -0.03em;
        color: {C["text"]};
        line-height: 1;
    }}
    .geo-wordmark span {{ color: {C["accent"]}; }}
    .geo-location {{
        font-family: 'IBM Plex Sans', sans-serif;
        font-size: 13px;
        color: {C["muted"]};
        font-weight: 400;
    }}
    .geo-period {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        color: {C["muted"]};
        margin-left: auto;
        letter-spacing: 0.06em;
    }}

    /* ── Status badge (top-right of header) ─────────────── */
    .status-badge {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        letter-spacing: 0.08em;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 500;
    }}

    /* ── KPI card (small, 3-up) ──────────────────────────── */
    .kpi-sm {{
        background: {C["surface"]};
        border: 1px solid {C["border"]};
        border-radius: 8px;
        padding: 12px 16px;
        height: 88px;
    }}
    .kpi-sm-label {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 9px;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: {C["muted"]};
        margin-bottom: 5px;
    }}
    .kpi-sm-value {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 22px;
        font-weight: 600;
        color: {C["text"]};
        line-height: 1.1;
    }}
    .kpi-sm-sub {{
        font-family: 'IBM Plex Sans', sans-serif;
        font-size: 10px;
        color: {C["muted"]};
        margin-top: 2px;
    }}

    /* ── Risk card (large, dominant) ─────────────────────── */
    .risk-card {{
        background: {C["surface"]};
        border: 1px solid {C["border"]};
        border-radius: 8px;
        padding: 14px 20px;
        height: 88px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }}
    .risk-card-label {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 9px;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: {C["muted"]};
        margin-bottom: 4px;
    }}
    .risk-card-value {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 24px;
        font-weight: 600;
        line-height: 1.1;
    }}
    .risk-card-desc {{
        font-family: 'IBM Plex Sans', sans-serif;
        font-size: 10px;
        margin-top: 3px;
        opacity: 0.8;
    }}

    /* ── Section label ───────────────────────────────────── */
    .sec-label {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 9px;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: {C["muted"]};
        margin: 10px 0 4px 0;
    }}

    /* ── Insight card ────────────────────────────────────── */
    .insight {{
        background: {C["surface"]};
        border: 1px solid {C["border"]};
        border-left: 3px solid {C["accent"]};
        border-radius: 6px;
        padding: 11px 16px;
        font-family: 'IBM Plex Sans', sans-serif;
        font-size: 13px;
        color: {C["muted"]};
        line-height: 1.55;
        margin-top: 4px;
    }}
    .insight strong {{ color: {C["text"]}; }}

    /* ── Sidebar nav ─────────────────────────────────────── */
    .nav-item {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        padding: 6px 0;
        color: {C["muted"]};
        border-bottom: 1px solid {C["border"]};
    }}
    .nav-item.active {{
        color: {C["accent"]};
        font-weight: 600;
    }}

    hr {{ border-color: {C["border"]}; margin: 8px 0; }}
    </style>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    # O dashboard usa o dataset final de Machine Learning.
    # Esse arquivo já contém as features criadas no Bloco 5, incluindo precip_acum3.
    df = pd.read_csv("data/geodry_dataset_ml_final.csv")
    df["data"] = pd.to_datetime(df["data"])

    df = df.sort_values("data").reset_index(drop=True)
    df["ano"] = df["data"].dt.year
    df["mes"] = df["data"].dt.month

    # Não recalcular precip_acum3 a partir de "precipitacao".
    # O CSV final não possui a coluna bruta "precipitacao"; ele já possui precip_acum3 pronta.
    required_columns = [
        "data",
        "precip_acum3",
        "umidade_solo",
        "temperatura_max",
        "ndvi_medio",
    ]

    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        st.error(
            "Colunas ausentes no arquivo geodry_dataset_ml_final.csv: "
            + ", ".join(missing_columns)
        )
        st.stop()

    return df


def classify_risk(ndvi: float) -> str:
    for label, meta in RISK.items():
        lo, hi = meta["range"]
        if lo <= ndvi < hi:
            return label
    return "Normal"


# ─────────────────────────────────────────────────────────────────────────────
# Charts
# ─────────────────────────────────────────────────────────────────────────────
def chart_annual_ndvi(df: pd.DataFrame) -> go.Figure:
    """
    Série anual do NDVI com:
    - faixa de referência histórica (média ± std)
    - destaque visual para anos de seca severa
    - marcador do último ano
    """
    by_year = df.groupby("ano")["ndvi_medio"].mean().reset_index()
    mu      = df["ndvi_medio"].mean()
    sigma   = df["ndvi_medio"].std()

    fig = go.Figure()

    # ── Faixa de referência histórica ────────────────────────────────────────
    fig.add_hrect(
        y0=mu - sigma, y1=mu + sigma,
        fillcolor="rgba(63,185,80,0.06)", line_width=0,
    )
    # Linha da média histórica
    fig.add_hline(
        y=mu,
        line=dict(color=C["muted"], width=1, dash="dot"),
        annotation_text=f"Média {mu:.3f}",
        annotation_position="right",
        annotation_font=dict(size=9, color=C["muted"], family=FONT),
    )
    # Linha limiar Atenção
    fig.add_hline(
        y=0.245,
        line=dict(color=C["warn"], width=1, dash="dash"),
        annotation_text="Limiar Atenção 0.245",
        annotation_position="right",
        annotation_font=dict(size=9, color=C["warn"], family=FONT),
    )

    # ── Destaque anos de seca (fundo vermelho) ────────────────────────────────
    drought_df = by_year[by_year["ano"].isin(DROUGHT_YEARS)]
    for _, row in drought_df.iterrows():
        fig.add_vrect(
            x0=row["ano"] - 0.4, x1=row["ano"] + 0.4,
            fillcolor="rgba(248,81,73,0.09)", line_width=0,
        )

    # ── Linha NDVI anual ──────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=by_year["ano"],
        y=by_year["ndvi_medio"],
        mode="lines+markers",
        name="NDVI Médio Anual",
        line=dict(color=C["accent"], width=2),
        marker=dict(
            size=[10 if a == by_year["ano"].max() else 5 for a in by_year["ano"]],
            color=[C["blue"] if a == by_year["ano"].max() else C["accent"]
                   for a in by_year["ano"]],
            symbol=["diamond" if a == by_year["ano"].max() else "circle"
                    for a in by_year["ano"]],
        ),
        hovertemplate="<b>%{x}</b><br>NDVI: %{y:.4f}<extra></extra>",
    ))

    # ── Anotação seca severa ──────────────────────────────────────────────────
    fig.add_annotation(
        x=2017, y=by_year[by_year["ano"] == 2017]["ndvi_medio"].values[0] - 0.008,
        text="Seca severa<br>2012–2019",
        showarrow=True,
        arrowhead=2, arrowcolor=C["danger"], arrowwidth=1,
        font=dict(size=9, color=C["danger"], family=FONT),
        ax=30, ay=30,
    )

    fig.update_layout(
        **PLOTLY_BASE,
        title=dict(
            text="NDVI Médio Anual · Petrolina (2000–2024)",
            font=dict(family=FONT, size=12, color=C["text"]),
            x=0, xanchor="left",
        ),
        height=270,
        margin=dict(l=8, r=8, t=36, b=8),
        showlegend=False,
        xaxis=dict(
            gridcolor=C["border"], linecolor=C["border"],
            tickfont=dict(color=C["muted"], size=9),
            dtick=4,
        ),
        yaxis=dict(
            gridcolor=C["border"], linecolor=C["border"],
            tickfont=dict(color=C["muted"], size=9),
            tickformat=".3f",
            range=[0.160, 0.340],
            title=dict(text="NDVI", font=dict(size=9, color=C["muted"])),
        ),
    )
    return fig


def chart_sparkline_24m(df: pd.DataFrame) -> go.Figure:
    """
    Sparkline compacta dos últimos 24 meses de NDVI.
    Faixas de risco como fundo. Sem eixos pesados.
    Ideal para leitura rápida da tendência recente.
    """
    last24 = df.tail(24).copy()

    fig = go.Figure()

    # Faixas de risco
    risk_bands = [
        (0.160, 0.200, "rgba(248,81,73,0.12)"),
        (0.200, 0.220, "rgba(210,153,34,0.10)"),
        (0.220, 0.245, "rgba(227,179,65,0.08)"),
        (0.245, 0.350, "rgba(63,185,80,0.06)"),
    ]
    for lo, hi, fill in risk_bands:
        fig.add_hrect(y0=lo, y1=hi, fillcolor=fill, line_width=0)

    # Área sob a curva
    fig.add_trace(go.Scatter(
        x=last24["data"],
        y=last24["ndvi_medio"],
        fill="tozeroy",
        fillcolor="rgba(63,185,80,0.07)",
        line=dict(color=C["accent"], width=0),
        showlegend=False,
        hoverinfo="skip",
    ))

    # Linha principal
    colors_line = [
        RISK[classify_risk(v)]["color"] for v in last24["ndvi_medio"]
    ]
    # Linha única com gradiente por segmento
    for i in range(len(last24) - 1):
        fig.add_trace(go.Scatter(
            x=last24["data"].iloc[i:i+2],
            y=last24["ndvi_medio"].iloc[i:i+2],
            mode="lines",
            line=dict(color=colors_line[i], width=2),
            showlegend=False,
            hoverinfo="skip",
        ))

    # Marcadores
    fig.add_trace(go.Scatter(
        x=last24["data"],
        y=last24["ndvi_medio"],
        mode="markers",
        marker=dict(size=4, color=colors_line, line=dict(width=0)),
        showlegend=False,
        hovertemplate="<b>%{x|%b %Y}</b><br>NDVI: %{y:.4f}<extra></extra>",
    ))

    # Ponto do último mês destacado
    last = last24.iloc[-1]
    last_color = RISK[classify_risk(last["ndvi_medio"])]["color"]
    fig.add_trace(go.Scatter(
        x=[last["data"]],
        y=[last["ndvi_medio"]],
        mode="markers+text",
        marker=dict(size=10, color=last_color,
                    line=dict(color=C["bg"], width=2)),
        text=[f'{last["ndvi_medio"]:.4f}'],
        textposition="top center",
        textfont=dict(size=9, color=C["text"], family=FONT),
        showlegend=False,
        hoverinfo="skip",
    ))

    fig.update_layout(
        **PLOTLY_BASE,
        title=dict(
            text="Tendência Recente · Últimos 24 Meses",
            font=dict(family=FONT, size=12, color=C["text"]),
            x=0, xanchor="left",
        ),
        height=270,
        xaxis=dict(
            gridcolor="rgba(33,38,45,0.5)",
            linecolor=C["border"],
            tickfont=dict(color=C["muted"], size=8),
            tickformat="%b\n%Y",
            dtick="M6",
        ),
        yaxis=dict(
            gridcolor="rgba(33,38,45,0.5)",
            linecolor=C["border"],
            tickfont=dict(color=C["muted"], size=8),
            tickformat=".3f",
            range=[0.160, 0.350],
        ),
        margin=dict(l=8, r=24, t=36, b=8),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Insight text
# ─────────────────────────────────────────────────────────────────────────────
def build_insight(df: pd.DataFrame, latest: pd.Series, risk_label: str) -> str:
    mu              = df["ndvi_medio"].mean()
    same_month_hist = df[df["mes"] == latest["data"].month]["ndvi_medio"].mean()
    delta_hist_pct  = (latest["ndvi_medio"] - mu) / mu * 100
    delta_seas_pct  = (latest["ndvi_medio"] - same_month_hist) / same_month_hist * 100
    sign_hist       = "acima" if delta_hist_pct >= 0 else "abaixo"
    sign_seas       = "acima" if delta_seas_pct >= 0 else "abaixo"

    last5   = df[df["ano"] >= 2020]
    pct_low = (last5["ndvi_medio"] < 0.22).sum() / len(last5) * 100

    period = latest["data"].strftime("%B de %Y")

    action_map = {
        "Crítico": "Recomenda-se acionar protocolos de emergência hídrica imediatamente.",
        "Alerta":  "Recomenda-se intensificar monitoramento e antecipar manejo de recursos hídricos.",
        "Atenção": "Recomenda-se acompanhar a precipitação das próximas semanas.",
        "Normal":  "Nenhuma ação preventiva urgente identificada.",
    }

    return (
        f"📌 <strong>Situação em {period}:</strong> "
        f"o NDVI observado em Petrolina-PE é de <strong>{latest['ndvi_medio']:.4f}</strong>, "
        f"{abs(delta_hist_pct):.1f}% {sign_hist} da média histórica geral "
        f"e {abs(delta_seas_pct):.1f}% {sign_seas} da média sazonal do mesmo mês. "
        f"Nos últimos 5 anos, <strong>{pct_low:.0f}%</strong> dos meses ficaram abaixo do "
        f"limiar de Atenção (NDVI &lt; 0.220), reflexo dos ciclos de déficit hídrico da região. "
        f"Risco atual classificado como <strong>{risk_label}</strong>. "
        f"{action_map[risk_label]}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar(risk_label: str, risk_color: str):
    with st.sidebar:
        # Wordmark
        st.markdown(
            f'<div style="font-family:\'IBM Plex Mono\',monospace;font-size:18px;'
            f'font-weight:600;color:{C["accent"]};letter-spacing:-0.02em;margin-bottom:18px;">'
            f'GEO<span style="color:{C["text"]}">DRY</span></div>',
            unsafe_allow_html=True,
        )

        # Nav
        st.markdown('<div class="nav-item active">🌍 &nbsp;01 · Situação Atual</div>', unsafe_allow_html=True)
        st.markdown('<div class="nav-item">🌧️ &nbsp;02 · Análise Climática</div>', unsafe_allow_html=True)
        st.markdown('<div class="nav-item">📡 &nbsp;03 · Previsão & Risco</div>', unsafe_allow_html=True)

        st.divider()

        # Legenda de risco
        st.markdown(
            f'<div style="font-family:\'IBM Plex Mono\',monospace;font-size:9px;'
            f'letter-spacing:0.12em;text-transform:uppercase;color:{C["muted"]};'
            f'margin-bottom:6px;">Níveis de Risco</div>',
            unsafe_allow_html=True,
        )
        for label, meta in RISK.items():
            lo, hi = meta["range"]
            hi_str  = f"{hi:.3f}" if hi < 9 else "—"
            weight  = "600" if label == risk_label else "400"
            opacity = "1" if label == risk_label else "0.65"
            st.markdown(
                f'<div style="font-family:\'IBM Plex Mono\',monospace;font-size:10px;'
                f'color:{meta["color"]};margin:4px 0;font-weight:{weight};opacity:{opacity};">'
                f'{meta["icon"]} {label} '
                f'<span style="color:{C["muted"]};font-weight:400;">'
                f'NDVI {lo:.3f}–{hi_str}</span></div>',
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown(
            f'<div style="font-size:10px;color:{C["muted"]};'
            f'font-family:\'IBM Plex Mono\',monospace;line-height:1.7;">'
            f'Fonte: NASA POWER<br>'
            f'NDVI: MODIS · Terra<br>'
            f'Petrolina · PE · Brasil<br>'
            f'2000–2024 · Mensal</div>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    inject_css()

    df      = load_data()
    latest  = df.iloc[-1]
    period  = latest["data"].strftime("%b %Y")

    ndvi_val     = latest["ndvi_medio"]
    precip_val   = latest["precip_acum3"]
    umid_solo    = latest["umidade_solo"]
    temp_max     = latest["temperatura_max"]
    risk_label   = classify_risk(ndvi_val)
    risk_meta    = RISK[risk_label]
    risk_color   = risk_meta["color"]

    # Sidebar
    render_sidebar(risk_label, risk_color)

    # ── Header ────────────────────────────────────────────────────────────────
    col_title, col_badge = st.columns([3, 1])
    with col_title:
        st.markdown(
            f'<div class="geo-header">'
            f'<div class="geo-wordmark"><span>GEO</span>DRY</div>'
            f'<div class="geo-location">Monitoramento de Seca · Petrolina, PE · Brasil</div>'
            f'<div class="geo-period">Dados até {period}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col_badge:
        st.markdown(
            f'<div style="text-align:right;padding-top:4px;">'
            f'<span class="status-badge" '
            f'style="background:rgba({_hex_to_rgb(risk_color)},0.15);'
            f'color:{risk_color};border:1px solid rgba({_hex_to_rgb(risk_color)},0.35);">'
            f'{risk_meta["icon"]} RISCO: {risk_label.upper()}'
            f'</span></div>',
            unsafe_allow_html=True,
        )

    # ── KPI row ───────────────────────────────────────────────────────────────
    mu           = df["ndvi_medio"].mean()
    delta_pct    = (ndvi_val - mu) / mu * 100
    arrow        = "▲" if delta_pct >= 0 else "▼"
    delta_color  = C["accent"] if delta_pct >= 0 else C["danger"]

    k1, k2, k3, k4 = st.columns([1, 1, 1, 1.4])

    with k1:
        st.markdown(
            f'<div class="kpi-sm">'
            f'<div class="kpi-sm-label">NDVI Atual</div>'
            f'<div class="kpi-sm-value">{ndvi_val:.4f}</div>'
            f'<div class="kpi-sm-sub" style="color:{delta_color};">'
            f'{arrow} {abs(delta_pct):.1f}% vs. média</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with k2:
        st.markdown(
            f'<div class="kpi-sm">'
            f'<div class="kpi-sm-label">Precip. Acum. 3M</div>'
            f'<div class="kpi-sm-value">{precip_val:.0f}<span style="font-size:13px;font-weight:400;"> mm</span></div>'
            f'<div class="kpi-sm-sub">Média hist.: {df["precip_acum3"].mean():.0f} mm</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with k3:
        st.markdown(
            f'<div class="kpi-sm">'
            f'<div class="kpi-sm-label">Umidade do Solo</div>'
            f'<div class="kpi-sm-value">{umid_solo:.2f}</div>'
            f'<div class="kpi-sm-sub">Temp. máx: {temp_max:.1f} °C</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with k4:
        st.markdown(
            f'<div class="risk-card" style="border-left:3px solid {risk_color};">'
            f'<div class="risk-card-label">Nível de Risco Atual</div>'
            f'<div class="risk-card-value" style="color:{risk_color};">'
            f'{risk_meta["icon"]} {risk_label}</div>'
            f'<div class="risk-card-desc" style="color:{risk_color};">'
            f'Ref.: {period} · {risk_meta["desc"]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # ── Gráficos ──────────────────────────────────────────────────────────────
    g1, g2 = st.columns([1.55, 1])

    with g1:
        fig_annual = chart_annual_ndvi(df)
        st.plotly_chart(fig_annual, use_container_width=True,
                        config={"displayModeBar": False})

    with g2:
        fig_spark = chart_sparkline_24m(df)
        st.plotly_chart(fig_spark, use_container_width=True,
                        config={"displayModeBar": False})

    # ── Insight ───────────────────────────────────────────────────────────────
    insight_html = build_insight(df, latest, risk_label)
    st.markdown(f'<div class="insight">{insight_html}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _hex_to_rgb(hex_color: str) -> str:
    """Convert #RRGGBB to 'R,G,B' string for rgba() CSS."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"{r},{g},{b}"


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
