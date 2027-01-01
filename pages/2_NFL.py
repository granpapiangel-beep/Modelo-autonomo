from __future__ import annotations

from datetime import datetime, timedelta, timezone
import html
import io
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from tactical_advisor_nfl import (
    auditar_parley_nfl_desde_texto,
    extraer_texto_captura_nfl,
)

EVALUATIONS_FILE = Path("historial_evaluaciones_nfl.csv")
INJURIES_FILE = Path("alertas_lesiones_nfl.json")
LOGO_FILE = Path("Logo de cristina.png")

st.set_page_config(
    page_title="NFL AI Cristina | Analytics",
    page_icon="🏈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background-color: #0E1117; color: #E2E8F0; }
      section[data-testid="stSidebar"] { background-color: #111827; }
      [data-testid="stMetricValue"] { color: #F8FAFC; font-weight: 800; }
      [data-testid="stMetricLabel"] { color: #94A3B8; }
      .main-title { font-size: clamp(2rem, 5vw, 3rem); font-weight: 800;
        background: linear-gradient(45deg, #10B981, #3B82F6);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
      .sub-title { color: #94A3B8; margin-top: -1rem; }
      .radar { width: 76px; height: 76px; margin: 18px auto; position: relative; }
      .radar:before, .radar:after { content: ""; position: absolute; inset: 0;
        border: 2px solid #10B981; border-radius: 50%; animation: pulse 2s linear infinite; }
      .radar:after { border-color: #3B82F6; animation-delay: 1s; }
      @keyframes pulse { from { transform: scale(.2); opacity: 1; }
        to { transform: scale(1.45); opacity: 0; } }
      @media (prefers-reduced-motion: reduce) { .radar:before, .radar:after { animation: none; } }

      .note-card { background-color: #161B26; border: 1px solid #263042; border-radius: 10px; padding: 14px 16px; margin: 8px 0 16px 0; display: flex; flex-direction: column; gap: 10px; }
      .note-item { padding: 10px 14px; border-radius: 8px; font-size: 0.95rem; line-height: 1.45; border-left: 4px solid #64748B; background-color: #1E2534; color: #E2E8F0; }
      .note-item b { color: #FFFFFF; font-weight: 700; }
      .note-analysis { border-left-color: #38BDF8; background-color: rgba(56, 189, 248, 0.08); }
      .note-pick { border-left-color: #10B981; background-color: rgba(16, 185, 129, 0.12); }
      .note-pick b { color: #6EE7B7; }
      .note-total { border-left-color: #F59E0B; background-color: rgba(245, 158, 11, 0.12); }
      .note-total b { color: #FCD34D; }
      .note-avoid { border-left-color: #EF4444; background-color: rgba(239, 68, 68, 0.12); }
      .note-avoid b { color: #FCA5A5; }

      .stat-row { display: flex; align-items: center; justify-content: space-between; padding: 6px 10px; margin-bottom: 6px; border-radius: 6px; background-color: #161B26; border: 1px solid #232B3A; font-size: 0.9rem; }
      .badge-signal { font-size: 0.75rem; font-weight: 700; padding: 2px 8px; border-radius: 999px; text-transform: uppercase; }
      .sig-VERDE { background-color: rgba(16, 185, 129, 0.18); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.4); }
      .sig-ROJO { background-color: rgba(239, 68, 68, 0.18); color: #F87171; border: 1px solid rgba(239, 68, 68, 0.4); }
      .sig-AMARILLO { background-color: rgba(245, 158, 11, 0.18); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.4); }

      /* Cajas del Auditor de Capturas NFL */
      .parley-box {
        background-color: #161B26;
        border: 1px solid #263042;
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
      }
      .parley-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 4px;
      }
      .tag-CONSERVAR { background: rgba(16, 185, 129, 0.2); color: #34D399; padding: 2px 8px; border-radius: 6px; font-weight: 700; font-size: 0.78rem; }
      .tag-AJUSTAR { background: rgba(245, 158, 11, 0.2); color: #FBBF24; padding: 2px 8px; border-radius: 6px; font-weight: 700; font-size: 0.78rem; }
      .tag-QUITAR { background: rgba(239, 68, 68, 0.2); color: #F87171; padding: 2px 8px; border-radius: 6px; font-weight: 700; font-size: 0.78rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def safe_text(value: Any, default: str = "N/A") -> str:
    if value is None or pd.isna(value):
        return default
    text = str(value).strip()
    return text if text and text.lower() not in {"nan", "none", "null"} else default


def safe_float(value: Any, default: float = float("nan")) -> float:
    if value is None:
        return default
    try:
        text = str(value).strip().lower().replace(",", ".")
        text = re.sub(r"\s*(pts|pt|%)\s*$", "", text)
        return float(text)
    except (TypeError, ValueError):
        return default


def sanitize_inline_html(raw_html: str) -> str:
    escaped = html.escape(raw_html)
    for tag in ("b", "i", "strong", "em"):
        escaped = re.sub(rf"&lt;{tag}&gt;", f"<{tag}>", escaped, flags=re.IGNORECASE)
        escaped = re.sub(rf"&lt;/{tag}&gt;", f"</{tag}>", escaped, flags=re.IGNORECASE)
    return escaped


def render_model_note(recommendation: str) -> None:
    parts = [p.strip() for p in re.split(r"<br\s*/?>", recommendation, flags=re.IGNORECASE) if p.strip()]
    if not parts:
        st.caption("Sin recomendación disponible.")
        return

    blocks_html: list[str] = ['<div class="note-card">']
    for part in parts:
        clean_part = re.sub(r"^•\s*", "", part)
        lower_part = clean_part.lower()

        if "evitar" in lower_part or "no apostar" in lower_part or "trampa" in lower_part:
            css_class = "note-avoid"
        elif "apuesta recomendada" in lower_part or "mejor opción" in lower_part or "moneyline" in lower_part or "spread" in lower_part:
            css_class = "note-pick"
        elif "totales" in lower_part or "over" in lower_part or "under" in lower_part:
            css_class = "note-total"
        else:
            css_class = "note-analysis"

        blocks_html.append(f'<div class="note-item {css_class}">{sanitize_inline_html(clean_part)}</div>')

    blocks_html.append("</div>")
    st.markdown("".join(blocks_html), unsafe_allow_html=True)


def procesar_imagen_boleto_nfl(image_bytes: bytes) -> str:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if max(img.size) > 1100:
        img.thumbnail((1100, 1100), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    buf.seek(0)
    return extraer_texto_captura_nfl(buf)


@st.cache_data(ttl=300, show_spinner=False)
def load_csv(path: str) -> tuple[pd.DataFrame, str | None]:
    try:
        return pd.read_csv(path, encoding="utf-8-sig"), None
    except FileNotFoundError:
        return pd.DataFrame(), f"No se encontró el archivo {Path(path).name}."
    except Exception as exc:
        return pd.DataFrame(), f"Error al leer {Path(path).name}: {exc}"


def load_injuries(path: Path) -> tuple[dict[str, Any], str | None]:
    if not path.is_file():
        return {"mensaje_general": "Sin bajas críticas registradas.", "alertas_criticas": []}, None
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict):
            raise ValueError("El contenido debe ser un objeto JSON.")
        alerts = data.get("alertas_criticas", [])
        data["alertas_criticas"] = alerts if isinstance(alerts, list) else []
        return data, None
    except Exception as exc:
        return {"mensaje_general": "No se pudieron cargar las alertas.", "alertas_criticas": []}, str(exc)


# Header
st.markdown('<p class="main-title">🏈 NFL AI Cristina</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Panel de análisis de Hándicaps, Totales y Factores Climáticos NFL.</p>', unsafe_allow_html=True)

with st.sidebar:
    if LOGO_FILE.is_file():
        st.image(str(LOGO_FILE), use_container_width=True)
    st.markdown("### 📡 Monitor IA Cristina")
    st.markdown('<div class="radar" aria-hidden="true"></div>', unsafe_allow_html=True)
    if st.button("↻ Actualizar datos", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    injury_data, injury_error = load_injuries(INJURIES_FILE)
    st.markdown("---")
    st.markdown(f"**Última actualización médica:** {safe_text(injury_data.get('ultima_actualizacion'))}")
    if injury_error:
        st.warning(f"No se pudieron cargar las alertas médicas: {injury_error}")

    alerts = injury_data.get("alertas_criticas", [])
    if alerts:
        st.markdown("#### 🏥 Reporte de Lesionados NFL")
        equipos_disp = ["Todos"] + sorted(
            {safe_text(a.get("equipo"), "") for a in alerts if isinstance(a, dict) and safe_text(a.get("equipo"), "")}
        )
        filtro_eq = st.selectbox("Filtrar equipo", equipos_disp, key="filtro_lesiones_nfl")

        filtradas = [
            a for a in alerts
            if isinstance(a, dict) and (filtro_eq == "Todos" or safe_text(a.get("equipo")) == filtro_eq)
        ]
        for alert in filtradas:
            jugador = safe_text(alert.get("jugador"), "Jugador")
            equipo = safe_text(alert.get("equipo"), "Equipo")
            posicion = safe_text(alert.get("posicion"), "N/A")
            motivo = safe_text(alert.get("motivo"), "Lesión")
            estatus = safe_text(alert.get("estatus"), "N/A")

            st.warning(
                f"**{jugador}** ({posicion} · {equipo})\n\n"
                f"Motivo: {motivo} · Estado: **{estatus}**"
            )
    else:
        st.success(safe_text(injury_data.get("mensaje_general"), "Sin bajas críticas."))

df, load_error = load_csv(str(EVALUATIONS_FILE))
if load_error:
    st.info("Esperando que Cristina ejecute sus primeras simulaciones. Ejecuta el archivo Bot_NFL.py para iniciar.")
    st.stop()

if "Semana" not in df.columns and "Fecha" in df.columns:
    df["Semana"] = df["Fecha"]

df["Semana_Clean"] = df.get("Semana", pd.Series(dtype=str)).astype(str).str.strip()
unique_weeks = sorted(
    {
        w for w in df["Semana_Clean"].tolist()
        if w and w.lower() not in {"nan", "none", "null"}
    },
    reverse=True,
)

if not unique_weeks:
    st.info("Esperando resultados... Ejecuta 'Bot_NFL.py' para que Cristina genere las predicciones y aparezcan aquí.")
    st.stop()

# Fecha actual en hora de México (UTC-6)
hoy_str = datetime.now(timezone(timedelta(hours=-6))).strftime("%Y-%m-%d")

# Prioridad: 1) Hoy, 2) Próxima fecha futura registrada, 3) Último registro disponible
fechas_futuras = [w for w in unique_weeks if w >= hoy_str]
if hoy_str in unique_weeks:
    default_week = hoy_str
elif fechas_futuras:
    default_week = min(fechas_futuras)
else:
    default_week = unique_weeks[0]

default_idx = unique_weeks.index(default_week)
selected_week = st.selectbox("Semana NFL", unique_weeks, index=default_idx)
matchups = df[df["Semana_Clean"] == selected_week].copy()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Encuentros", len(matchups))
mean_prob = pd.to_numeric(matchups.get("Prob_Ganador_Pct"), errors="coerce").mean()
c2.metric("Probabilidad media", f"{mean_prob:.1f}%" if pd.notna(mean_prob) else "N/D")
c3.metric("Semana", selected_week)
c4.metric("Estado", "Datos de Cristina Cargados")

# ==============================================================================
# SECCIÓN ESCÁNER DE CAPTURAS NFL (PLAYER PROPS, SPREAD, TOTALES Y ML)
# ==============================================================================
with st.expander("📸 Auditar mi Captura de Boleto NFL (Props, Spread, Totales y ML)", expanded=False):
    st.caption("Sube la captura de pantalla de tu parley o apuesta NFL (PNG/JPG) para cruzarla con proyecciones, clima, lesiones y estadísticas reales de jugadores.")
    uploaded_ticket_nfl = st.file_uploader("Sube tu captura NFL aquí", type=["png", "jpg", "jpeg"], key="uploader_nfl")
    if uploaded_ticket_nfl is not None:
        col_img, col_res = st.columns([1, 1.4])
        with col_img:
            st.image(uploaded_ticket_nfl, caption="Boleto NFL cargado", use_container_width=True)
        with col_res:
            with st.spinner("Leyendo boleto NFL y cruzando estadísticas..."):
                try:
                    texto_detectado = procesar_imagen_boleto_nfl(uploaded_ticket_nfl.getvalue())
                    diagnosticos = auditar_parley_nfl_desde_texto(texto_detectado, matchups, alerts)
                    if not diagnosticos:
                        st.warning("No se identificaron selecciones de la semana NFL seleccionada. Asegúrate de haber elegido la fecha correcta arriba.")
                    else:
                        for idx_d, diag in enumerate(diagnosticos, start=1):
                            accion = diag["accion"]
                            tag_cls = "tag-CONSERVAR" if accion == "CONSERVAR" else ("tag-AJUSTAR" if "AJUSTAR" in accion else "tag-QUITAR")
                            st.markdown(
                                f"""
                                <div class="parley-box">
                                  <div class="parley-header">
                                    <strong>#{idx_d} · {html.escape(diag['partido'])}</strong>
                                    <span class="{tag_cls}">{html.escape(accion)}</span>
                                  </div>
                                  <div style="color:#E2E8F0; font-size:0.9rem; margin-top:4px;">{sanitize_inline_html(diag['detalle'])}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                    with st.expander("Ver texto crudo detectado en la imagen"):
                        st.text(texto_detectado)
                except Exception as exc:
                    st.error(f"Error procesando la captura NFL: {exc}")

st.divider()

for _, row in matchups.iterrows():
    home = safe_text(row.get("home_team"), "Local")
    away = safe_text(row.get("away_team"), "Visitante")

    winner = safe_text(row.get("Pred_Ganador", "N/A"))
    probability = safe_float(row.get("Prob_Ganador_Pct", 0.0))
    spread = safe_float(row.get("spread_line", float("nan")))
    total_line = safe_float(row.get("total_line", float("nan")))

    techado = row.get("es_techado", False)
    viento = safe_float(row.get("viento_efectivo", 0.0))
    home_qb_out = safe_float(row.get("home_qb_out", 0))
    away_qb_out = safe_float(row.get("away_qb_out", 0))

    with st.container():
        st.markdown(f"### 🏈 {home} vs {away}")
        left, right = st.columns(2)

        with left:
            st.write(f"🏆 Favorito Proyectado: **{winner}** ({probability:.1f}%)")
            if spread == 0.0 and (home_qb_out > 0 or away_qb_out > 0):
                texto_spread = "🚫 Línea congelada por Vegas (Incertidumbre de QB)"
            elif spread == 0.0:
                texto_spread = "⚖️ Pick 'em (0.0)"
            else:
                texto_spread = spread if np.isfinite(spread) else "N/D"
            st.caption(f"Línea de Apuesta (Vegas): {texto_spread}")

        with right:
            st.markdown("**Mercado de Totales**")
            st.write(f"Línea Total: **{total_line if np.isfinite(total_line) else 'N/D'}**")
            st.caption("Clima y Techo impactan directamente esta proyección.")

        st.markdown("**Factores Situacionales Clave**")
        sit_c1, sit_c2 = st.columns(2)

        with sit_c1:
            roof_status = "Domos / Cerrado" if techado else "Aire Libre"
            roof_sig = "VERDE" if techado else ("AMARILLO" if viento < 15 else "ROJO")
            st.markdown(
                f'<div class="stat-row"><span><strong>Clima/Estadio:</strong> {roof_status}</span>'
                f'<span class="badge-signal sig-{roof_sig}">Viento: {viento} mph</span></div>',
                unsafe_allow_html=True,
            )

        with sit_c2:
            qb_status = "Ambos QB1 Sanos"
            qb_sig = "VERDE"
            if home_qb_out > 0 or away_qb_out > 0:
                qb_status = f"Baja QB: {'Local' if home_qb_out else ''} {'Visitante' if away_qb_out else ''}"
                qb_sig = "ROJO"
            st.markdown(
                f'<div class="stat-row"><span><strong>Estatus Quarterback:</strong></span>'
                f'<span class="badge-signal sig-{qb_sig}">{qb_status}</span></div>',
                unsafe_allow_html=True,
            )

        st.markdown("**Nota del Modelo NFL**")
        recommendation = safe_text(row.get("Recomendacion_Autonoma"), "Sin recomendación generada aún.")
        render_model_note(recommendation)

        picks_jug = safe_text(row.get("Picks_Jugadores"), "")
        if picks_jug and picks_jug != "N/A":
            with st.expander("🏃🎯 Picks de Jugadores (Clima y Promedios Reales)", expanded=True):
                render_model_note(picks_jug)

        st.divider()
