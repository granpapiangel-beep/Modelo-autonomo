import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

ARCHIVO_HISTORIAL = Path("historial_evaluaciones_nfl.csv")

st.set_page_config(page_title="Auditor NFL | Cristina", page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
    .metric-box { background-color: #161B26; padding: 15px; border-radius: 10px; border: 1px solid #263042; text-align: center; }
    .metric-value { font-size: 2rem; font-weight: bold; color: #38BDF8; }
    .metric-sub { font-size: 0.85rem; color: #94A3B8; margin-top: 4px; }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("📊 Auditor de Rendimiento NFL")
st.markdown("Evalúa la precisión de Cristina en Moneyline, Altas/Bajas y detecta rebeliones fallidas contra Las Vegas.")

if not ARCHIVO_HISTORIAL.is_file():
    st.warning("No se encontró el archivo historial_evaluaciones_nfl.csv.")
    st.stop()

df = pd.read_csv(ARCHIVO_HISTORIAL)

if "Puntaje_Local_Real" not in df.columns or "Puntaje_Visita_Real" not in df.columns:
    st.info("Aún no hay partidos terminados con marcador final registrado para auditar.")
    st.stop()

evaluados = df[df["Puntaje_Local_Real"].notna() & df["Puntaje_Visita_Real"].notna()].copy()

if evaluados.empty:
    st.info("Aún no hay partidos NFL finalizados en el historial. En cuanto terminen los juegos de la semana, aparecerán aquí.")
    st.stop()

# 1. Moneyline
evaluados["Ganador_Real"] = np.where(
    evaluados["Puntaje_Local_Real"] > evaluados["Puntaje_Visita_Real"],
    evaluados["home_team"],
    evaluados["away_team"]
)
evaluados["Acierto_ML"] = evaluados["Pred_Ganador"] == evaluados["Ganador_Real"]

# 2. Altas y Bajas (Over/Under)
evaluados["Total_Real"] = evaluados["Puntaje_Local_Real"] + evaluados["Puntaje_Visita_Real"]
evaluados["total_line_num"] = pd.to_numeric(evaluados.get("total_line"), errors="coerce")
evaluados["sim_num"] = pd.to_numeric(evaluados.get("Promedio_Simulado"), errors="coerce")

ou_validos = evaluados[
    evaluados["total_line_num"].notna() &
    evaluados["sim_num"].notna() &
    (evaluados["Total_Real"] != evaluados["total_line_num"])
].copy()

if not ou_validos.empty:
    ou_validos["Pred_Over"] = ou_validos["sim_num"] > ou_validos["total_line_num"]
    ou_validos["Real_Over"] = ou_validos["Total_Real"] > ou_validos["total_line_num"]
    ou_validos["Acierto_OU"] = ou_validos["Pred_Over"] == ou_validos["Real_Over"]
    win_rate_ou = ou_validos["Acierto_OU"].mean() * 100
    error_prom = (ou_validos["Total_Real"] - ou_validos["sim_num"]).abs().mean()
else:
    win_rate_ou = 0.0
    error_prom = np.nan

# 3. Rebeliones Fallidas vs Vegas
evaluados["Rebelion_Fallida"] = evaluados.apply(
    lambda r: ("Underdog" in str(r.get("Recomendacion_Autonoma", ""))) and (r.get("Pred_Ganador") != r.get("Ganador_Real")),
    axis=1
)

# Tarjetas principales
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f'<div class="metric-box">Partidos Auditados<div class="metric-value">{len(evaluados)}</div></div>', unsafe_allow_html=True)
with c2:
    ml_rate = evaluados["Acierto_ML"].mean() * 100
    st.markdown(f'<div class="metric-box">Acierto Moneyline<div class="metric-value">{ml_rate:.1f}%</div></div>', unsafe_allow_html=True)
with c3:
    color_ou = "#10B981" if win_rate_ou >= 54.0 else ("#F59E0B" if win_rate_ou >= 50.0 else "#EF4444")
    st.markdown(
        f'<div class="metric-box">Acierto Altas/Bajas<div class="metric-value" style="color:{color_ou};">{win_rate_ou:.1f}%</div>'
        f'<div class="metric-sub">Error prom: {error_prom:.1f} pts</div></div>' if np.isfinite(error_prom) else
        f'<div class="metric-box">Acierto Altas/Bajas<div class="metric-value">N/D</div></div>',
        unsafe_allow_html=True
    )
with c4:
    trampas = int(evaluados["Rebelion_Fallida"].sum())
    st.markdown(f'<div class="metric-box">Rebeliones Fallidas<div class="metric-value" style="color:#EF4444;">{trampas}</div></div>', unsafe_allow_html=True)

st.divider()
st.subheader("📋 Historial Auditado NFL")
cols = [c for c in ["Fecha", "home_team", "away_team", "Pred_Ganador", "Ganador_Real", "Puntaje_Local_Real", "Puntaje_Visita_Real", "spread_line", "total_line", "Promedio_Simulado"] if c in evaluados.columns]
st.dataframe(evaluados[cols], use_container_width=True)
