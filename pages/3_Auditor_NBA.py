import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

ARCHIVO_HISTORIAL = Path("historial_evaluaciones_nba.csv")

st.set_page_config(page_title="Auditor de Rendimiento", page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
    .metric-box { background-color: #161B26; padding: 15px; border-radius: 10px; border: 1px solid #263042; text-align: center; }
    .metric-value { font-size: 2rem; font-weight: bold; color: #38BDF8; }
    .win { color: #10B981; font-weight: bold; }
    .loss { color: #EF4444; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True
)

st.title("📊 Auditor de Rendimiento NBA")
st.markdown("Analiza la precisión de Stephy y detecta en qué escenarios está perdiendo contra Las Vegas.")

if not ARCHIVO_HISTORIAL.is_file():
    st.warning("No se encontró el historial de evaluaciones.")
    st.stop()

df = pd.read_csv(ARCHIVO_HISTORIAL)
evaluados = df[df["Puntaje_Local_Real"].notna() & df["Puntaje_Visita_Real"].notna()].copy()

if evaluados.empty:
    st.info("Aún no hay partidos con resultados finales registrados para auditar.")
    st.stop()

# Cálculos de resultados reales
evaluados["Ganador_Real"] = np.where(evaluados["Puntaje_Local_Real"] > evaluados["Puntaje_Visita_Real"], evaluados["Local"], evaluados["Visitante"])
evaluados["Margen_Real"] = evaluados["Puntaje_Local_Real"] - evaluados["Puntaje_Visita_Real"]
evaluados["Acierto_Moneyline"] = evaluados["Pred_Ganador"] == evaluados["Ganador_Real"]

# Detección de "Trampas de Vegas" (Cuando el bot apostó por el Underdog y Las Vegas tenía un favorito fuerte)
evaluados["Divergencia_Vegas"] = False
evaluados["Rebelion_Fallida"] = False

for idx, row in evaluados.iterrows():
    try:
        spread = float(row.get("Line_Apuesta", 0)) # Simplificación para detectar línea
        pred_ganador = row.get("Pred_Ganador")
        ganador_real = row.get("Ganador_Real")
        
        # Si el modelo fue en contra del sentido común de Vegas
        if "Underdog" in str(row.get("Parley_Tipo")):
            evaluados.at[idx, "Divergencia_Vegas"] = True
            if pred_ganador != ganador_real:
                evaluados.at[idx, "Rebelion_Fallida"] = True
    except:
        pass

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown('<div class="metric-box">Partidos Auditados<div class="metric-value">{}</div></div>'.format(len(evaluados)), unsafe_allow_html=True)
with col2:
    win_rate = evaluados["Acierto_Moneyline"].mean() * 100
    st.markdown('<div class="metric-box">Acierto Promedio (ML)<div class="metric-value">{:.1f}%</div></div>'.format(win_rate), unsafe_allow_html=True)
with col3:
    trampas = evaluados["Rebelion_Fallida"].sum()
    st.markdown('<div class="metric-box">Rebeliones Fallidas vs Vegas<div class="metric-value" style="color:#EF4444;">{}</div></div>'.format(trampas), unsafe_allow_html=True)

st.divider()
st.subheader("🔍 Análisis de Divergencias (Errores contra el Favorito)")
errores_vegas = evaluados[evaluados["Rebelion_Fallida"] == True]

if not errores_vegas.empty:
    st.dataframe(errores_vegas[["Fecha", "Local", "Visitante", "Pred_Ganador", "Ganador_Real", "Parley_Tipo", "Parley_Detalle"]], use_container_width=True)
else:
    st.success("No se han detectado trampas de Vegas fallidas recientemente.")
