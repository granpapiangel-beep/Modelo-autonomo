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

# Columna unificada de Acierto_OU (NaN en empates o líneas inválidas)
ou_valido_mask = (
    evaluados["Line_Apuesta_Num"].notna()
    & (evaluados["Total_Real"] != evaluados["Line_Apuesta_Num"])
    & (evaluados["Pred_OU_Clean"].isin(["OVER", "DEBAJO", "UNDER"]))
)
es_over_real_all = evaluados["Total_Real"] > evaluados["Line_Apuesta_Num"]
pred_es_over_all = evaluados["Pred_OU_Clean"] == "OVER"
evaluados["Acierto_OU"] = np.where(
    ou_valido_mask,
    ((pred_es_over_all & es_over_real_all) | (~pred_es_over_all & ~es_over_real_all)).astype(float),
    np.nan
)

ou_validos = evaluados[ou_valido_mask].copy()
if not ou_validos.empty:
    win_rate_ou = ou_validos["Acierto_OU"].mean() * 100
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
    evaluados["Promedio_Simulado_Num"] = pd.to_numeric(evaluados["Promedio_Simulado"], errors="coerce")
    evaluados["Error_Abs"] = (evaluados["Total_Real"] - evaluados["Promedio_Simulado_Num"]).abs()
    error_promedio_pts = evaluados["Error_Abs"].mean()
else:
    evaluados["Error_Abs"] = np.nan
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

# ==============================================================================
# 4. EVOLUCIÓN DEL MARGEN DE ERROR (POR DÍA Y POR SEMANA)
# ==============================================================================
st.subheader("📈 Evolución de Precisión y Margen de Error")

df_trend = evaluados.copy()
df_trend["Fecha_DT"] = pd.to_datetime(df_trend.get("Fecha"), errors="coerce")
df_trend = df_trend.dropna(subset=["Fecha_DT"]).sort_values("Fecha_DT")

if not df_trend.empty:
    # Comparativa: Últimos 7 días vs Histórico General
    fecha_max = df_trend["Fecha_DT"].max()
    df_7d = df_trend[df_trend["Fecha_DT"] >= (fecha_max - pd.Timedelta(days=6))]

    err_hist = df_trend["Error_Abs"].mean()
    err_7d = df_7d["Error_Abs"].mean()
    ml_hist = df_trend["Acierto_Moneyline"].mean() * 100
    ml_7d = df_7d["Acierto_Moneyline"].mean() * 100
    ou_hist = df_trend["Acierto_OU"].mean() * 100
    ou_7d = df_7d["Acierto_OU"].mean() * 100

    k1, k2, k3 = st.columns(3)
    k1.metric(
        "Error Promedio (Últimos 7 días)",
        f"{err_7d:.1f} pts" if pd.notna(err_7d) else "N/D",
        delta=f"{err_7d - err_hist:+.1f} pts vs histórico" if pd.notna(err_7d) and pd.notna(err_hist) else None,
        delta_color="inverse",
    )
    k2.metric(
        "Acierto ML (Últimos 7 días)",
        f"{ml_7d:.1f}%",
        delta=f"{ml_7d - ml_hist:+.1f}% vs histórico",
    )
    k3.metric(
        "Acierto Totales (Últimos 7 días)",
        f"{ou_7d:.1f}%" if pd.notna(ou_7d) else "N/D",
        delta=f"{ou_7d - ou_hist:+.1f}% vs histórico" if pd.notna(ou_7d) and pd.notna(ou_hist) else None,
    )

    tab_dia, tab_sem = st.tabs(["📅 Por Día", "🗓️ Por Semana"])

    with tab_dia:
        resumen_dia = (
            df_trend.groupby(df_trend["Fecha_DT"].dt.strftime("%Y-%m-%d"))
            .agg(
                Juegos=("Acierto_Moneyline", "count"),
                Error_Prom_Pts=("Error_Abs", "mean"),
                Acierto_ML_Pct=("Acierto_Moneyline", lambda x: round(x.mean() * 100, 1)),
                Acierto_OU_Pct=("Acierto_OU", lambda x: round(x.mean() * 100, 1) if x.notna().any() else np.nan),
            )
            .round(1)
        )
        resumen_dia.index.name = "Fecha"
        st.caption("Error Promedio Diario (mientras más baja la línea, más preciso es el modelo)")
        st.line_chart(resumen_dia[["Error_Prom_Pts"]], use_container_width=True)
        st.dataframe(resumen_dia.sort_index(ascending=False), use_container_width=True)

    with tab_sem:
        df_trend["Semana"] = df_trend["Fecha_DT"].dt.to_period("W").apply(lambda r: r.start_time.strftime("%Y-%m-%d"))
        resumen_sem = (
            df_trend.groupby("Semana")
            .agg(
                Juegos=("Acierto_Moneyline", "count"),
                Error_Prom_Pts=("Error_Abs", "mean"),
                Acierto_ML_Pct=("Acierto_Moneyline", lambda x: round(x.mean() * 100, 1)),
                Acierto_OU_Pct=("Acierto_OU", lambda x: round(x.mean() * 100, 1) if x.notna().any() else np.nan),
            )
            .round(1)
        )
        st.caption("Error Promedio Semanal (ideal para validar si la estabilidad mejora semana a semana)")
        st.line_chart(resumen_sem[["Error_Prom_Pts"]], use_container_width=True)
        st.dataframe(resumen_sem.sort_index(ascending=False), use_container_width=True)
else:
    st.info("No hay fechas válidas suficientes para graficar la evolución temporal.")

st.divider()

# Tabla de Rebeliones Fallidas
st.subheader("🔍 Análisis de Divergencias (Errores contra el Favorito)")
errores_vegas = evaluados[evaluados["Rebelion_Fallida"] == True]

if not errores_vegas.empty:
    cols_mostrar = [c for c in ["Fecha", "Local", "Visitante", "Pred_Ganador", "Ganador_Real", "Parley_Tipo", "Parley_Detalle"] if c in errores_vegas.columns]
    st.dataframe(errores_vegas[cols_mostrar], use_container_width=True)
else:
    st.success("No se han detectado trampas de Vegas fallidas recientemente.")
