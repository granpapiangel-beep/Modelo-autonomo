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
    .win { color: #10B981; font-weight: bold; }
    .loss { color: #EF4444; font-weight: bold; }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("📊 Auditor de Rendimiento NFL")
st.markdown("Evalúa la precisión de Cristina en Moneyline, Altas/Bajas, evolución del margen de error y rebeliones fallidas contra Las Vegas.")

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

# 1. Cálculos de Moneyline (manejando posibles empates NFL)
evaluados["Ganador_Real"] = np.where(
    evaluados["Puntaje_Local_Real"] > evaluados["Puntaje_Visita_Real"],
    evaluados["home_team"],
    np.where(
        evaluados["Puntaje_Visita_Real"] > evaluados["Puntaje_Local_Real"],
        evaluados["away_team"],
        "Empate"
    )
)
ml_sin_empate = evaluados["Ganador_Real"] != "Empate"
evaluados["Acierto_ML"] = np.where(
    ml_sin_empate,
    (evaluados["Pred_Ganador"] == evaluados["Ganador_Real"]).astype(float),
    np.nan
)

# 2. Cálculos de Altas y Bajas (Over/Under) y Error Absoluto
evaluados["Total_Real"] = evaluados["Puntaje_Local_Real"] + evaluados["Puntaje_Visita_Real"]
evaluados["total_line_num"] = pd.to_numeric(evaluados.get("total_line"), errors="coerce")
evaluados["sim_num"] = pd.to_numeric(evaluados.get("Promedio_Simulado"), errors="coerce")
evaluados["Error_Abs"] = (evaluados["Total_Real"] - evaluados["sim_num"]).abs()

evaluados["Pred_OU_Clean"] = np.where(
    evaluados["sim_num"] > evaluados["total_line_num"],
    "OVER",
    np.where(evaluados["sim_num"] < evaluados["total_line_num"], "UNDER", "NEUTRO")
)

ou_valido_mask = (
    evaluados["total_line_num"].notna()
    & evaluados["sim_num"].notna()
    & (evaluados["Total_Real"] != evaluados["total_line_num"])
    & (evaluados["Pred_OU_Clean"].isin(["OVER", "UNDER"]))
)
es_over_real_all = evaluados["Total_Real"] > evaluados["total_line_num"]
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
    unders = ou_validos[ou_validos["Pred_OU_Clean"] == "UNDER"]
    rate_over = overs["Acierto_OU"].mean() * 100 if not overs.empty else 0.0
    rate_under = unders["Acierto_OU"].mean() * 100 if not unders.empty else 0.0
else:
    win_rate_ou = 0.0
    rate_over = 0.0
    rate_under = 0.0

error_promedio_pts = evaluados["Error_Abs"].mean()

# 3. Rebeliones Fallidas vs Vegas
evaluados["Rebelion_Fallida"] = evaluados.apply(
    lambda r: (
        ("Underdog" in str(r.get("Recomendacion_Autonoma", "")) or "Underdog" in str(r.get("Parley_Tipo", "")))
        and (r.get("Ganador_Real") != "Empate")
        and (r.get("Pred_Ganador") != r.get("Ganador_Real"))
    ),
    axis=1
)

# Tarjetas principales
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f'<div class="metric-box">Partidos Auditados<div class="metric-value">{len(evaluados)}</div></div>',
        unsafe_allow_html=True
    )
with c2:
    ml_rate = evaluados["Acierto_ML"].mean() * 100 if evaluados["Acierto_ML"].notna().any() else 0.0
    st.markdown(
        f'<div class="metric-box">Acierto Moneyline<div class="metric-value">{ml_rate:.1f}%</div></div>',
        unsafe_allow_html=True
    )
with c3:
    color_ou = "#10B981" if win_rate_ou >= 54.0 else ("#F59E0B" if win_rate_ou >= 50.0 else "#EF4444")
    st.markdown(
        f'<div class="metric-box">Acierto Altas/Bajas<div class="metric-value" style="color:{color_ou};">{win_rate_ou:.1f}%</div>'
        f'<div class="metric-sub">Sobre {len(ou_validos)} juegos sin empate</div></div>',
        unsafe_allow_html=True
    )
with c4:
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
st.subheader("📈 Evolución de Precisión y Margen de Error NFL")

df_trend = evaluados.copy()
df_trend["Fecha_DT"] = pd.to_datetime(df_trend.get("Fecha"), errors="coerce")
df_trend = df_trend.dropna(subset=["Fecha_DT"]).sort_values("Fecha_DT")

if not df_trend.empty:
    # Comparativa: Últimos 7 días vs Histórico General
    fecha_max = df_trend["Fecha_DT"].max()
    df_7d = df_trend[df_trend["Fecha_DT"] >= (fecha_max - pd.Timedelta(days=6))]

    err_hist = df_trend["Error_Abs"].mean()
    err_7d = df_7d["Error_Abs"].mean()
    ml_hist = df_trend["Acierto_ML"].mean() * 100
    ml_7d = df_7d["Acierto_ML"].mean() * 100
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
        f"{ml_7d:.1f}%" if pd.notna(ml_7d) else "N/D",
        delta=f"{ml_7d - ml_hist:+.1f}% vs histórico" if pd.notna(ml_7d) and pd.notna(ml_hist) else None,
    )
    k3.metric(
        "Acierto Totales (Últimos 7 días)",
        f"{ou_7d:.1f}%" if pd.notna(ou_7d) else "N/D",
        delta=f"{ou_7d - ou_hist:+.1f}% vs histórico" if pd.notna(ou_7d) and pd.notna(ou_hist) else None,
    )

    tab_dia, tab_sem = st.tabs(["📅 Por Jornada / Día", "🗓️ Por Semana"])

    with tab_dia:
        resumen_dia = (
            df_trend.groupby(df_trend["Fecha_DT"].dt.strftime("%Y-%m-%d"))
            .agg(
                Juegos=("home_team", "count"),
                Error_Prom_Pts=("Error_Abs", "mean"),
                Acierto_ML_Pct=("Acierto_ML", lambda x: round(x.mean() * 100, 1) if x.notna().any() else np.nan),
                Acierto_OU_Pct=("Acierto_OU", lambda x: round(x.mean() * 100, 1) if x.notna().any() else np.nan),
            )
            .round(1)
        )
        resumen_dia.index.name = "Fecha"
        st.caption("Error Promedio por Fecha (mientras más baja la línea, más preciso es el modelo)")
        st.line_chart(resumen_dia[["Error_Prom_Pts"]], use_container_width=True)
        st.dataframe(resumen_dia.sort_index(ascending=False), use_container_width=True)

    with tab_sem:
        df_trend["Semana"] = df_trend["Fecha_DT"].dt.to_period("W").apply(lambda r: r.start_time.strftime("%Y-%m-%d"))
        resumen_sem = (
            df_trend.groupby("Semana")
            .agg(
                Juegos=("home_team", "count"),
                Error_Prom_Pts=("Error_Abs", "mean"),
                Acierto_ML_Pct=("Acierto_ML", lambda x: round(x.mean() * 100, 1) if x.notna().any() else np.nan),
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
    cols_err = [c for c in ["Fecha", "home_team", "away_team", "Pred_Ganador", "Ganador_Real", "Parley_Tipo", "Parley_Pick"] if c in errores_vegas.columns]
    st.dataframe(errores_vegas[cols_err], use_container_width=True)
else:
    st.success("No se han detectado trampas de Vegas fallidas recientemente.")

st.divider()

# Historial completo
st.subheader("📋 Historial Auditado NFL")
cols = [c for c in ["Fecha", "home_team", "away_team", "Pred_Ganador", "Ganador_Real", "Puntaje_Local_Real", "Puntaje_Visita_Real", "spread_line", "total_line", "Promedio_Simulado", "Error_Abs"] if c in evaluados.columns]
st.dataframe(evaluados[cols].sort_values(by="Fecha", ascending=False), use_container_width=True)
