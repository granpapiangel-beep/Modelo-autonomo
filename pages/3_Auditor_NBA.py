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
    .metric-sub { font-size: 0.85rem; color: #94A3B8; margin-top: 4px; }
    .win { color: #10B981; font-weight: bold; }
    .loss { color: #EF4444; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True
)

st.title("📊 Auditor de Rendimiento NBA")
st.markdown("Analiza la precisión de Stephy en Moneyline, Altas/Bajas y detecta en qué escenarios está perdiendo contra Las Vegas.")

if not ARCHIVO_HISTORIAL.is_file():
    st.warning("No se encontró el historial de evaluaciones.")
    st.stop()

df = pd.read_csv(ARCHIVO_HISTORIAL)
evaluados = df[df["Puntaje_Local_Real"].notna() & df["Puntaje_Visita_Real"].notna()].copy()

if evaluados.empty:
    st.info("Aún no hay partidos con resultados finales registrados para auditar.")
    st.stop()

# 1. Cálculos de Moneyline
evaluados["Ganador_Real"] = np.where(
    evaluados["Puntaje_Local_Real"] > evaluados["Puntaje_Visita_Real"],
    evaluados["Local"],
    evaluados["Visitante"]
)
evaluados["Acierto_Moneyline"] = evaluados["Pred_Ganador"] == evaluados["Ganador_Real"]

# 2. Cálculos de Altas y Bajas (Over/Under)
evaluados["Total_Real"] = evaluados["Puntaje_Local_Real"] + evaluados["Puntaje_Visita_Real"]
evaluados["Line_Apuesta_Num"] = pd.to_numeric(evaluados.get("Line_Apuesta"), errors="coerce")
evaluados["Pred_OU_Clean"] = evaluados.get("Pred_OU", "").astype(str).str.upper().str.strip()

# Filtramos solo partidos con línea válida y que no hayan quedado en empate exacto (push)
ou_validos = evaluados[
    evaluados["Line_Apuesta_Num"].notna() &
    (evaluados["Total_Real"] != evaluados["Line_Apuesta_Num"]) &
    (evaluados["Pred_OU_Clean"].isin(["OVER", "DEBAJO", "UNDER"]))
].copy()

if not ou_validos.empty:
    es_over_real = ou_validos["Total_Real"] > ou_validos["Line_Apuesta_Num"]
    pred_es_over = ou_validos["Pred_OU_Clean"] == "OVER"
    ou_validos["Acierto_OU"] = (pred_es_over & es_over_real) | (~pred_es_over & ~es_over_real)
    win_rate_ou = ou_validos["Acierto_OU"].mean() * 100
    
    # Desglose Over vs Under
    overs = ou_validos[ou_validos["Pred_OU_Clean"] == "OVER"]
    unders = ou_validos[ou_validos["Pred_OU_Clean"].isin(["DEBAJO", "UNDER"])]
    rate_over = overs["Acierto_OU"].mean() * 100 if not overs.empty else 0.0
    rate_under = unders["Acierto_OU"].mean() * 100 if not unders.empty else 0.0
else:
    win_rate_ou = 0.0
    rate_over = 0.0
    rate_under = 0.0

# Error promedio en puntos totales
if "Promedio_Simulado" in evaluados.columns:
    sim_num = pd.to_numeric(evaluados["Promedio_Simulado"], errors="coerce")
    error_promedio_pts = (evaluados["Total_Real"] - sim_num).abs().mean()
else:
    error_promedio_pts = np.nan

# 3. Detección de "Trampas de Vegas"
evaluados["Rebelion_Fallida"] = False
for idx, row in evaluados.iterrows():
    if "Underdog" in str(row.get("Parley_Tipo", "")) and row.get("Pred_Ganador") != row.get("Ganador_Real"):
        evaluados.at[idx, "Rebelion_Fallida"] = True

# Tarjetas principales
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(
        f'<div class="metric-box">Partidos Auditados<div class="metric-value">{len(evaluados)}</div></div>',
        unsafe_allow_html=True
    )
with col2:
    win_rate_ml = evaluados["Acierto_Moneyline"].mean() * 100
    st.markdown(
        f'<div class="metric-box">Acierto Moneyline<div class="metric-value">{win_rate_ml:.1f}%</div></div>',
        unsafe_allow_html=True
    )
with col3:
    color_ou = "#10B981" if win_rate_ou >= 54.0 else ("#F59E0B" if win_rate_ou >= 50.0 else "#EF4444")
    st.markdown(
        f'<div class="metric-box">Acierto Altas/Bajas<div class="metric-value" style="color:{color_ou};">{win_rate_ou:.1f}%</div>'
        f'<div class="metric-sub">Sobre {len(ou_validos)} juegos sin empate</div></div>',
        unsafe_allow_html=True
    )
with col4:
    trampas = int(evaluados["Rebelion_Fallida"].sum())
    st.markdown(
        f'<div class="metric-box">Rebeliones Fallidas vs Vegas<div class="metric-value" style="color:#EF4444;">{trampas}</div></div>',
        unsafe_allow_html=True
    )

st.divider()

# Desglose de Altas y Bajas
st.subheader("🎯 Desglose de Totales (Altas vs Bajas)")
c_ou1, c_ou2, c_ou3 = st.columns(3)
c_ou1.metric("Acierto en Altas (OVER)", f"{rate_over:.1f}%", f"{len(overs) if not ou_validos.empty else 0} picks")
c_ou2.metric("Acierto en Bajas (UNDER)", f"{rate_under:.1f}%", f"{len(unders) if not ou_validos.empty else 0} picks")
c_ou3.metric("Error Promedio en Total", f"{error_promedio_pts:.1f} pts" if np.isfinite(error_promedio_pts) else "N/D")

st.divider()

# Tabla de Rebeliones Fallidas
st.subheader("🔍 Análisis de Divergencias (Errores contra el Favorito)")
errores_vegas = evaluados[evaluados["Rebelion_Fallida"] == True]

if not errores_vegas.empty:
    cols_mostrar = [c for c in ["Fecha", "Local", "Visitante", "Pred_Ganador", "Ganador_Real", "Parley_Tipo", "Parley_Detalle"] if c in errores_vegas.columns]
    st.dataframe(errores_vegas[cols_mostrar], use_container_width=True)
else:
    st.success("No se han detectado trampas de Vegas fallidas recientemente.")
