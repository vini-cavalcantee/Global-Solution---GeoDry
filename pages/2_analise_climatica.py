"""
GeoDry — Página 2: Análise Climática
-------------------------------------
Layout: 2 colunas lado a lado (sem scroll)
- Esq: Precipitação acumulada 3M + faixa de anomalia
- Dir: Heatmap NDVI por mês × ano
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Configuração da página ──────────────────────────────────────────────────
st.set_page_config(
    page_title="GeoDry · Análise Climática",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paleta GeoDry ────────────────────────────────────────────────────────────
COLORS = {
    "bg":          "#0D1117",
    "surface":     "#161B22",
    "border":      "#21262D",
    "text":        "#E6EDF3",
    "muted":       "#8B949E",
    "accent":      "#3FB950",       # verde NDVI
    "accent2":     "#58A6FF",       # azul chuva
    "warn":        "#D29922",
    "danger":      "#F85149",
    "normal":      "#3FB950",
    "precip_pos":  "rgba(63,185,80,0.25)",   # acima da média
    "precip_neg":  "rgba(248,81,73,0.20)",   # abaixo da média
}

FONT = "IBM Plex Mono"

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family=FONT, color=COLORS["text"], size=11),
    margin=dict(l=10, r=10, t=36, b=10),
    xaxis=dict(
        gridcolor=COLORS["border"],
        linecolor=COLORS["border"],
        tickfont=dict(color=COLORS["muted"]),
    ),
    yaxis=dict(
        gridcolor=COLORS["border"],
        linecolor=COLORS["border"],
        tickfont=dict(color=COLORS["muted"]),
    ),
)

# ── CSS ──────────────────────────────────────────────────────────────────────
def inject_css():
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

    html, body, [data-testid="stAppViewContainer"] {{
        background-color: {COLORS["bg"]};
        color: {COLORS["text"]};
        font-family: 'IBM Plex Sans', sans-serif;
    }}

    [data-testid="stSidebar"] {{
        background-color: {COLORS["surface"]};
        border-right: 1px solid {COLORS["border"]};
    }}

    /* Insight card */
    .insight-card {{
        background: {COLORS["surface"]};
        border: 1px solid {COLORS["border"]};
        border-left: 3px solid {COLORS["accent2"]};
        border-radius: 6px;
        padding: 12px 16px;
        margin: 8px 0 0 0;
        font-family: 'IBM Plex Sans', sans-serif;
        font-size: 13px;
        color: {COLORS["muted"]};
        line-height: 1.5;
    }}

    .insight-card strong {{
        color: {COLORS["text"]};
    }}

    /* Section header */
    .section-header {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        letter-spacing: 0.12em;
        color: {COLORS["muted"]};
        text-transform: uppercase;
        margin-bottom: 4px;
    }}

    /* Page title */
    .page-title {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 20px;
        font-weight: 600;
        color: {COLORS["text"]};
        letter-spacing: -0.02em;
        margin-bottom: 2px;
    }}

    .page-subtitle {{
        font-family: 'IBM Plex Sans', sans-serif;
        font-size: 13px;
        color: {COLORS["muted"]};
        margin-bottom: 16px;
    }}

    /* Anomaly badge row */
    .badge-row {{
        display: flex;
        gap: 10px;
        margin: 8px 0;
    }}
    .badge {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        padding: 3px 9px;
        border-radius: 4px;
    }}
    .badge-pos {{ background: rgba(63,185,80,0.15); color: {COLORS["accent"]}; border: 1px solid rgba(63,185,80,0.3); }}
    .badge-neg {{ background: rgba(248,81,73,0.15); color: {COLORS["danger"]}; border: 1px solid rgba(248,81,73,0.3); }}
    .badge-neu {{ background: rgba(88,166,255,0.12); color: {COLORS["accent2"]}; border: 1px solid rgba(88,166,255,0.25); }}

    /* Divider */
    hr {{ border-color: {COLORS["border"]}; margin: 10px 0; }}

    /* Hide streamlit header */
    [data-testid="stHeader"] {{ background: transparent; }}
    </style>
    """, unsafe_allow_html=True)


# ── Data loading ─────────────────────────────────────────────────────────────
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
    if "precip_acum3" not in df.columns:
        st.error("Coluna 'precip_acum3' não encontrada no arquivo geodry_dataset_ml_final.csv.")
        st.stop()

    # Média histórica de precip_acum3 por mês para calcular anomalia percentual.
    media_mensal = df.groupby("mes")["precip_acum3"].mean().rename("media_precip_acum3")
    df = df.merge(media_mensal, on="mes", how="left")

    df["anomalia_pct"] = np.where(
        df["media_precip_acum3"] != 0,
        (df["precip_acum3"] - df["media_precip_acum3"]) / df["media_precip_acum3"] * 100,
        0
    )

    return df


def build_precip_chart(df, ano_ini, ano_fim):
    """Série temporal: precip_acum3 + faixa de anomalia colorida."""
    mask = (df["ano"] >= ano_ini) & (df["ano"] <= ano_fim)
    d = df[mask].copy()

    # Classificar anomalia
    pos = d["anomalia_pct"] >= 0
    neg = d["anomalia_pct"] < 0

    fig = go.Figure()

    # ── Faixa de anomalia positiva ──
    fig.add_trace(go.Scatter(
        x=pd.concat([d.loc[pos, "data"], d.loc[pos, "data"].iloc[::-1]]),
        y=pd.concat([d.loc[pos, "precip_acum3"], d.loc[pos, "media_precip_acum3"].iloc[::-1]]),
        fill="toself",
        fillcolor=COLORS["precip_pos"],
        line=dict(width=0),
        showlegend=False,
        name="Acima da média",
        hoverinfo="skip",
    ))

    # ── Faixa de anomalia negativa ──
    fig.add_trace(go.Scatter(
        x=pd.concat([d.loc[neg, "data"], d.loc[neg, "data"].iloc[::-1]]),
        y=pd.concat([d.loc[neg, "precip_acum3"], d.loc[neg, "media_precip_acum3"].iloc[::-1]]),
        fill="toself",
        fillcolor=COLORS["precip_neg"],
        line=dict(width=0),
        showlegend=False,
        name="Abaixo da média",
        hoverinfo="skip",
    ))

    # ── Linha da média histórica ──
    fig.add_trace(go.Scatter(
        x=d["data"],
        y=d["media_precip_acum3"],
        mode="lines",
        line=dict(color=COLORS["muted"], width=1, dash="dot"),
        name="Média histórica",
        hoverinfo="skip",
    ))

    # ── Linha da precipitação acumulada ──
    fig.add_trace(go.Scatter(
        x=d["data"],
        y=d["precip_acum3"],
        mode="lines",
        line=dict(color=COLORS["accent2"], width=1.8),
        name="Precip. Acum. 3M",
        hovertemplate="<b>%{x|%b %Y}</b><br>Precip. 3M: %{y:.0f} mm<extra></extra>",
    ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(
            text="Precipitação Acumulada 3M · Anomalia",
            font=dict(family=FONT, size=13, color=COLORS["text"]),
            x=0,
            xanchor="left",
        ),
        height=340,
        legend=dict(
            orientation="h",
            x=0,
            y=-0.12,
            font=dict(size=10, color=COLORS["muted"]),
            bgcolor="rgba(0,0,0,0)",
        ),
    )

    fig.update_yaxes(
        title_text="mm",
        title_font=dict(size=10, color=COLORS["muted"])
    )

    return fig


def build_heatmap(df, ano_ini, ano_fim):
    """Heatmap NDVI médio por mês × ano."""
    mask = (df["ano"] >= ano_ini) & (df["ano"] <= ano_fim)
    d = df[mask].copy()

    pivot = d.pivot_table(index="mes", columns="ano", values="ndvi_medio", aggfunc="mean")
    pivot.index = ["Jan","Fev","Mar","Abr","Mai","Jun","Jul","Ago","Set","Out","Nov","Dez"]

    # Colorscale: vermelho (baixo) → amarelo → verde (alto)
    colorscale = [
        [0.0,  "#7B2D2D"],
        [0.25, "#C0392B"],
        [0.45, "#D4AC0D"],
        [0.65, "#82B547"],
        [1.0,  "#27AE60"],
    ]

    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=[str(c) for c in pivot.columns],
        y=pivot.index.tolist(),
        colorscale=colorscale,
        zmin=0.10, zmax=0.55,
        text=np.round(pivot.values, 2),
        texttemplate="%{text}",
        textfont=dict(size=8, color="white", family=FONT),
        colorbar=dict(
            title=dict(text="NDVI", font=dict(size=10, color=COLORS["muted"])),
            tickfont=dict(size=9, color=COLORS["muted"]),
            len=0.85,
            thickness=10,
        ),
        hovertemplate="<b>%{y} / %{x}</b><br>NDVI: %{z:.3f}<extra></extra>",
    ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(
            text="NDVI Médio por Mês e Ano",
            font=dict(family=FONT, size=13, color=COLORS["text"]),
            x=0,
            xanchor="left",
        ),
        height=340,
    )

    fig.update_xaxes(
        tickangle=-45,
        tickfont=dict(size=9, color=COLORS["muted"]),
        dtick=4
    )

    fig.update_yaxes(
        autorange="reversed",
        tickfont=dict(size=10, color=COLORS["muted"])
    )

    return fig


def compute_insights(df, ano_ini, ano_fim):
    """Gera insights textuais automaticamente a partir dos dados."""
    mask = (df["ano"] >= ano_ini) & (df["ano"] <= ano_fim)
    d = df[mask].copy()

    # Meses com anomalia negativa severa (< -40%)
    n_deficit = (d["anomalia_pct"] < -40).sum()
    pct_deficit = n_deficit / len(d) * 100

    # Correlação precipitação × NDVI
    corr = d["precip_acum3"].corr(d["ndvi_medio"])

    # NDVI médio nos meses de déficit vs normal
    ndvi_deficit = d.loc[d["anomalia_pct"] < -40, "ndvi_medio"].mean()
    ndvi_normal  = d.loc[d["anomalia_pct"] >= 0,  "ndvi_medio"].mean()

    # Ano com menor NDVI médio
    pior_ano = d.groupby("ano")["ndvi_medio"].mean().idxmin()

    return {
        "n_deficit":    n_deficit,
        "pct_deficit":  pct_deficit,
        "corr":         corr,
        "ndvi_deficit": ndvi_deficit,
        "ndvi_normal":  ndvi_normal,
        "pior_ano":     pior_ano,
    }


# ── Main render ──────────────────────────────────────────────────────────────
def render_page2():
    inject_css()

    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(
            f'<div style="font-family:\'IBM Plex Mono\',monospace; font-size:18px; '
            f'font-weight:600; color:{COLORS["accent"]}; letter-spacing:-0.02em; '
            f'margin-bottom:20px;">GEO<span style="color:{COLORS["text"]}">DRY</span></div>',
            unsafe_allow_html=True
        )
        st.markdown(f'<div class="section-header">Navegação</div>', unsafe_allow_html=True)
        st.caption("Use o menu lateral nativo do Streamlit para navegar entre as páginas.")

        st.divider()
        st.markdown(f'<div class="section-header">Período</div>', unsafe_allow_html=True)
        ano_ini = st.slider("Início", 2000, 2022, 2000, key="ano_ini_p2")
        ano_fim = st.slider("Fim",    2002, 2024, 2024, key="ano_fim_p2")

        if ano_ini > ano_fim:
            ano_ini, ano_fim = ano_fim, ano_ini

        st.divider()
        st.markdown(
            f'<div style="font-size:11px; color:{COLORS["muted"]}; font-family:\'IBM Plex Mono\',monospace;">'
            f'Fonte: NASA POWER<br>Petrolina · PE · Brasil<br>2000–2024</div>',
            unsafe_allow_html=True
        )

    # ── Carrega dados ─────────────────────────────────────────────────────────
    df = load_data()
    ins = compute_insights(df, ano_ini, ano_fim)

    # ── Título da página ──────────────────────────────────────────────────────
    st.markdown(
        '<div class="page-title">Padrões Climáticos e Vegetação</div>'
        '<div class="page-subtitle">Como a precipitação explica o comportamento do NDVI em Petrolina</div>',
        unsafe_allow_html=True
    )

    # ── Badge row ─────────────────────────────────────────────────────────────
    corr_label = "forte" if abs(ins["corr"]) > 0.6 else "moderada"
    st.markdown(f"""
    <div class="badge-row">
        <span class="badge badge-neu">Correlação Precip × NDVI: {ins["corr"]:.2f} ({corr_label})</span>
        <span class="badge badge-neg">{ins["pct_deficit"]:.0f}% dos meses com déficit hídrico severo</span>
        <span class="badge badge-neg">Pior ano: {ins["pior_ano"]}</span>
    </div>
    """, unsafe_allow_html=True)

    # ── Gráficos lado a lado ──────────────────────────────────────────────────
    col_left, col_right = st.columns([1.25, 0.85])

    with col_left:
        fig_precip = build_precip_chart(df, ano_ini, ano_fim)
        st.plotly_chart(fig_precip, use_container_width=True, config={"displayModeBar": False})

    with col_right:
        fig_heat = build_heatmap(df, ano_ini, ano_fim)
        st.plotly_chart(fig_heat, use_container_width=True, config={"displayModeBar": False})

    # ── Insight card ──────────────────────────────────────────────────────────
    delta_ndvi = ((ins["ndvi_normal"] - ins["ndvi_deficit"]) / ins["ndvi_normal"] * 100
                  if ins["ndvi_normal"] else 0)

    st.markdown(f"""
    <div class="insight-card">
        📌 <strong>Insight principal:</strong>
        No período {ano_ini}–{ano_fim}, meses com <strong>déficit hídrico severo</strong>
        (precipitação acumulada &gt;40% abaixo da média) registraram NDVI médio de
        <strong>{ins["ndvi_deficit"]:.3f}</strong>,
        contra <strong>{ins["ndvi_normal"]:.3f}</strong> nos meses normais —
        uma queda de <strong>{delta_ndvi:.1f}%</strong> na cobertura vegetal.
        A correlação entre precipitação acumulada 3M e NDVI é de
        <strong>{ins["corr"]:.2f}</strong>, confirmando que a chuva acumulada
        é o principal preditor do modelo Ridge.
    </div>
    """, unsafe_allow_html=True)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    render_page2()
