import re
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from memoria_equipos_nba import (
    cargar_memoria_equipos,
    agregar_observacion_manual,
    ESCENARIOS_BASE,
)
from memoria_equipos_nfl import (
    cargar_memoria_equipos_nfl,
    agregar_observacion_manual_nfl,
    ESCENARIOS_NFL,
)

ARCHIVO_NBA = Path("historial_evaluaciones_nba.csv")
ARCHIVO_NFL = Path("historial_evaluaciones_nfl.csv")

# 1. Configuración de la página (Ocultamos el menú lateral al inicio)
st.set_page_config(
    page_title="Centro IA Deportiva",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# 2. CSS para darle estilo moderno y centrado
st.markdown(
    """
    <style>
    .titulo-principal { text-align: center; font-size: 2.8rem; font-weight: 800; margin-bottom: 0.2rem; }
    .subtitulo { text-align: center; color: #94A3B8; margin-bottom: 2.2rem; font-size: 1.1rem; }
    .pick-card {
        background-color: #161B26;
        border: 1px solid #263042;
        border-left: 4px solid #10B981;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    .pick-card-b {
        background-color: #161B26;
        border: 1px solid #263042;
        border-left: 4px solid #F59E0B;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    .pick-title { font-size: 1.05rem; font-weight: 700; color: #F8FAFC; }
    .pick-meta { font-size: 0.85rem; color: #94A3B8; margin-top: 3px; }
    .pick-prob { color: #10B981; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True
)


def _extraer_momio(texto_pick: str) -> float | None:
    m = re.search(r"@\s*~?(\d+(?:\.\d+)?)", str(texto_pick))
    if m:
        try:
            val = float(m.group(1))
            if 1.01 <= val <= 15.0:
                return val
        except ValueError:
            pass
    return None


def _cargar_candidatos_combinados(max_picks: int = 3) -> list[dict]:
    tz_mexico = timezone(timedelta(hours=-6))
    hoy_str = datetime.now(tz_mexico).strftime("%Y-%m-%d")
    candidatos = []

    # --- 1. CANDIDATOS NBA ---
    if ARCHIVO_NBA.is_file():
        try:
            df_nba = pd.read_csv(ARCHIVO_NBA)
            if not df_nba.empty and "Fecha" in df_nba.columns:
                df_nba["Fecha_Str"] = df_nba["Fecha"].astype(str).str.slice(0, 10)
                pend_nba = df_nba[df_nba["Fecha_Str"] >= hoy_str].copy()
                if "Puntaje_Local_Real" in pend_nba.columns:
                    pend_nba = pend_nba[pend_nba["Puntaje_Local_Real"].isna()]

                for _, row in pend_nba.iterrows():
                    semaforo = str(row.get("Semaforo_Ganador", "")).upper()
                    if "ROJO" in semaforo:
                        continue
                    pick = str(row.get("Parley_Pick", "")).strip()
                    prob = pd.to_numeric(row.get("Parley_Prob"), errors="coerce")
                    score = pd.to_numeric(row.get("Parley_Score"), errors="coerce")
                    score_ef = float(score) if pd.notna(score) and score > 0 else (float(prob) if pd.notna(prob) else 0.0)
                    if not pick or pick.lower() == "nan" or pd.isna(prob) or score_ef < 74.0:
                        continue

                    tipo = str(row.get("Parley_Tipo", "")).strip()
                    detalle = str(row.get("Parley_Detalle", "")).strip()
                    if detalle.lower() == "nan":
                        detalle = ""

                    candidatos.append({
                        "deporte": "NBA",
                        "icono": "🏀",
                        "fecha": row["Fecha_Str"],
                        "partido": f"{row.get('Local', '')} vs {row.get('Visitante', '')}",
                        "pick": pick,
                        "tipo": tipo if tipo.lower() != "nan" else "Alta Probabilidad",
                        "prob": float(prob),
                        "score": score_ef,
                        "tier": "Tier A" if (score_ef >= 80.0 or "VERDE" in semaforo) else "Tier B",
                        "detalle": detalle,
                        "momio": _extraer_momio(pick),
                    })
        except Exception:
            pass

    # --- 2. CANDIDATOS NFL ---
    if ARCHIVO_NFL.is_file():
        try:
            df_nfl = pd.read_csv(ARCHIVO_NFL)
            if not df_nfl.empty and "Fecha" in df_nfl.columns:
                df_nfl["Fecha_Str"] = df_nfl["Fecha"].astype(str).str.slice(0, 10)
                pend_nfl = df_nfl[df_nfl["Fecha_Str"] >= hoy_str].copy()
                if "Puntaje_Local_Real" in pend_nfl.columns:
                    pend_nfl = pend_nfl[pend_nfl["Puntaje_Local_Real"].isna()]

                for _, row in pend_nfl.iterrows():
                    semaforo = str(row.get("Semaforo_Ganador", "")).upper()
                    if "ROJO" in semaforo:
                        continue
                    pick = str(row.get("Parley_Pick", "")).strip()
                    prob = pd.to_numeric(row.get("Parley_Prob"), errors="coerce")
                    score = pd.to_numeric(row.get("Parley_Score"), errors="coerce")
                    score_ef = float(score) if pd.notna(score) and score > 0 else (float(prob) if pd.notna(prob) else 0.0)
                    if not pick or pick.lower() == "nan" or pd.isna(prob) or score_ef < 74.0:
                        continue

                    tipo = str(row.get("Parley_Tipo", "")).strip()
                    rec = str(row.get("Recomendacion_Autonoma", ""))
                    m_det = re.search(r"\[([^\]]+)\]", rec)
                    detalle = m_det.group(1).strip() if m_det else ""

                    candidatos.append({
                        "deporte": "NFL",
                        "icono": "🏈",
                        "fecha": row["Fecha_Str"],
                        "partido": f"{row.get('home_team', '')} vs {row.get('away_team', '')}",
                        "pick": pick,
                        "tipo": tipo if tipo.lower() != "nan" else "Alta Probabilidad",
                        "prob": float(prob),
                        "score": score_ef,
                        "tier": "Tier A" if (score_ef >= 80.0 or "VERDE" in semaforo) else "Tier B",
                        "detalle": detalle,
                        "momio": _extraer_momio(pick),
                    })
        except Exception:
            pass

    # Ordenar priorizando Tier A y mayor Score con memoria
    candidatos.sort(
        key=lambda x: (
            1 if x["tier"] == "Tier A" else 0,
            x["score"],
            1 if "moneyline" in x["tipo"].lower() or "(ml)" in x["pick"].lower() else 0,
        ),
        reverse=True,
    )

    parley_final = []
    partidos_vistos = set()
    for c in candidatos:
        llave = (c["deporte"], c["fecha"], c["partido"])
        if llave in partidos_vistos:
            continue
        parley_final.append(c)
        partidos_vistos.add(llave)
        if len(parley_final) >= max_picks:
            break

    return parley_final


st.markdown('<div class="titulo-principal">Modelos Predictivos</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitulo">Selecciona tu asistente de Inteligencia Artificial.</div>', unsafe_allow_html=True)

# 3. Creación de las "Tarjetas" (Columnas con borde)
col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        if Path("Logo de stephy.png").is_file():
            st.image("Logo de stephy.png", use_container_width=True)
        else:
            st.markdown("<h1 style='text-align: center; font-size: 4rem;'>🏀</h1>", unsafe_allow_html=True)

        st.markdown("### NBA AI Stephy")
        st.caption("Proyecciones de baloncesto, hándicaps, puntajes totales y bajas médicas.")
        st.write("")
        st.page_link("pages/1_NBA.py", label="Abrir Stephy", icon="🏀", use_container_width=True)

with col2:
    with st.container(border=True):
        if Path("Logo de cristina.png").is_file():
            st.image("Logo de cristina.png", use_container_width=True)
        else:
            st.markdown("<h1 style='text-align: center; font-size: 4rem;'>🏈</h1>", unsafe_allow_html=True)

        st.markdown("### NFL AI Cristina")
        st.caption("Simulador con análisis de clima, techo y ausencias críticas de Quarterbacks.")
        st.write("")
        st.page_link("pages/2_NFL.py", label="Abrir Cristina", icon="🏈", use_container_width=True)

st.divider()

# 4. Botón de Parlay Combinado (NBA + NFL) - Tier A
st.markdown("### 🎯 Parlay Combinado Más Seguro (Top 3 · Tier A)")
st.caption("Cruza los pronósticos activos de Stephy (NBA) y Cristina (NFL) usando el Score con Memoria de Escenarios (prioriza Tier A ≥ 80).")

if st.button("🔥 Armar mi Parlay (NBA + NFL)", type="primary", use_container_width=True):
    picks = _cargar_candidatos_combinados(max_picks=3)

    if not picks:
        st.warning("No hay picks activos con Score ≥ 74 disponibles para hoy o próximos días en NBA/NFL. Ejecuta primero la actualización de los bots.")
    else:
        momio_total = 1.0
        tiene_todos_momios = True
        prob_combinada = 1.0

        for idx, p in enumerate(picks, start=1):
            prob_combinada *= (p["prob"] / 100.0)
            if p["momio"]:
                momio_total *= p["momio"]
            else:
                tiene_todos_momios = False

            clase_card = "pick-card" if p["tier"] == "Tier A" else "pick-card-b"
            detalle_html = f"<br><i>{p['detalle']}</i>" if p["detalle"] else ""
            st.markdown(
                f"""
                <div class="{clase_card}">
                    <div class="pick-title">{idx}. {p['icono']} [{p['deporte']} · {p['tier']}] {p['pick']}</div>
                    <div class="pick-meta">
                        <b>{p['partido']}</b> ({p['fecha']}) · {p['tipo']} ·
                        Score Memoria: <span class="pick-prob">{p['score']:.1f}</span> ·
                        Probabilidad: <span class="pick-prob">{p['prob']:.1f}%</span>{detalle_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        m1, m2, m3 = st.columns(3)
        m1.metric("Selecciones", f"{len(picks)} / 3")
        m2.metric("Prob. Combinada Est.", f"{prob_combinada * 100:.1f}%")
        m3.metric("Cuota Aprox. Parlay", f"{momio_total:.2f}x" if tiene_todos_momios else "Variable")

st.divider()

# 5. Panel Visual de Memoria de Equipos ("Rectángulo" NBA y NFL)
st.markdown("### 🧠 Memoria de Equipos (Rectángulo NBA & NFL)")
st.caption("Consulta la dependencia de estrellas, historial de errores por escenario y agrega observaciones manuales para entrenar el criterio del bot.")

liga_mem = st.radio(
    "Selecciona liga",
    ["🏀 NBA", "🏈 NFL"],
    horizontal=True,
    label_visibility="collapsed",
)

es_nba = liga_mem == "🏀 NBA"
memoria_actual = cargar_memoria_equipos() if es_nba else cargar_memoria_equipos_nfl()
equipos_dict = memoria_actual.get("equipos", {})

if not equipos_dict:
    st.info(
        f"Aún no hay memoria generada para {'NBA' if es_nba else 'NFL'}. "
        f"Ejecuta `{'bot_actualizado.py' if es_nba else 'Bot_NFL.py'}` para construir el rectángulo automáticamente."
    )
else:
    lista_equipos = sorted(equipos_dict.keys())
    equipo_sel = st.selectbox("Selecciona un equipo", lista_equipos, key=f"sel_eq_{liga_mem}")
    ficha = equipos_dict[equipo_sel]
    identidad = ficha.get("identidad", {})

    with st.container(border=True):
        st.markdown(f"#### 📋 Rectángulo: {equipo_sel}")
        if es_nba:
            c1, c2, c3 = st.columns(3)
            c1.metric("Estrella Principal", identidad.get("estrella_principal") or "N/D")
            c2.metric("Dependencia PRA", f"{identidad.get('dependencia_estrella_pct', 0.0)}%")
            c3.metric("Nivel Dependencia", identidad.get("nivel_dependencia", "MEDIA"))
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("QB1", identidad.get("qb_principal") or "N/D")
            c2.metric("Estilo Ofensivo", identidad.get("estilo_ofensivo", "EQUILIBRADO"))
            c3.metric("% Yardas Pase", f"{identidad.get('pct_yardas_pase', 50.0)}%")

        plantilla = ficha.get("plantilla_clave", [])
        if plantilla:
            st.markdown("**Plantilla Clave**")
            df_plantilla = pd.DataFrame(plantilla)
            st.dataframe(df_plantilla, use_container_width=True, hide_index=True)

        escenarios = ficha.get("memoria_escenarios", {})
        if escenarios:
            st.markdown("**Memoria de Errores por Escenario**")
            filas_esc = []
            for esc_nombre, datos_esc in escenarios.items():
                filas_esc.append({
                    "Escenario": esc_nombre,
                    "Aciertos": datos_esc.get("aciertos", 0),
                    "Fallos": datos_esc.get("fallos", 0),
                    "Ajuste Confianza": f"{datos_esc.get('ajuste_confianza', 0.0):+.1f} pts",
                    "Última Nota": datos_esc.get("ultima_nota", ""),
                })
            st.dataframe(pd.DataFrame(filas_esc), use_container_width=True, hide_index=True)

        obs_manuales = ficha.get("observaciones_manuales", [])
        if obs_manuales:
            st.markdown("**Observaciones Manuales Activas**")
            for obs in obs_manuales:
                st.markdown(
                    f"- **[{obs.get('escenario', 'TODOS')}]** ({obs.get('ajuste_extra', 0.0):+.1f} pts): "
                    f"{obs.get('observacion', '')} *({obs.get('fecha', '')})*"
                )

    with st.expander("➕ Agregar observación manual a este equipo"):
        with st.form(key=f"form_obs_{liga_mem}_{equipo_sel}"):
            opciones_esc = list(ESCENARIOS_BASE if es_nba else ESCENARIOS_NFL) + ["TODOS"]
            esc_sel = st.selectbox("Escenario donde aplica", opciones_esc)
            texto_obs = st.text_area(
                "Observación táctica",
                placeholder="Ej. Sin Shai en cancha ante rivales débiles el equipo se vuelve promedio y no cubre spread.",
            )
            ajuste_val = st.slider(
                "Ajuste extra de confianza (puntos de Score)",
                min_value=-15.0,
                max_value=15.0,
                value=-5.0,
                step=1.0,
            )
            guardar_btn = st.form_submit_button("💾 Guardar en memoria", use_container_width=True)

            if guardar_btn:
                if not texto_obs.strip():
                    st.warning("Escribe una observación antes de guardar.")
                else:
                    if es_nba:
                        agregar_observacion_manual(equipo_sel, esc_sel, texto_obs.strip(), ajuste_val)
                    else:
                        agregar_observacion_manual_nfl(equipo_sel, esc_sel, texto_obs.strip(), ajuste_val)
                    st.success(f"Observación guardada para {equipo_sel} ({esc_sel}).")
                    st.rerun()

st.divider()
st.info("💡 Sistemas en línea y listos para ejecutar simulaciones.")
