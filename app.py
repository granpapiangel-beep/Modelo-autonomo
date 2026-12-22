import re
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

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


def _cargar_candidatos_combinados() -> list[dict]:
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
                    if not pick or pick.lower() == "nan" or pd.isna(prob) or prob < 66.0:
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
                    pick = str(row.get("Parley_Pick", "")).strip()
                    prob = pd.to_numeric(row.get("Parley_Prob"), errors="coerce")
                    if not pick or pick.lower() == "nan" or pd.isna(prob) or prob < 66.0:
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
                        "detalle": detalle,
                        "momio": _extraer_momio(pick),
                    })
        except Exception:
            pass

    # Ordenar por mayor probabilidad real (ligero desempate a favor de Moneyline)
    candidatos.sort(
        key=lambda x: (x["prob"], 1 if "moneyline" in x["tipo"].lower() or "(ml)" in x["pick"].lower() else 0),
        reverse=True,
    )

    # Seleccionar los mejores 4 de partidos distintos
    parley_final = []
    partidos_vistos = set()
    for c in candidatos:
        llave = (c["deporte"], c["fecha"], c["partido"])
        if llave in partidos_vistos:
            continue
        parley_final.append(c)
        partidos_vistos.add(llave)
        if len(parley_final) >= 4:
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

# 4. Botón de Parlay Combinado (NBA + NFL)
st.markdown("### 🎯 Parlay Combinado Más Seguro (Top 4)")
st.caption("Cruza automáticamente los pronósticos activos de Stephy (NBA) y Cristina (NFL) para elegir los 4 picks con mayor probabilidad.")

if st.button("🔥 Armar mi Parlay (NBA + NFL)", type="primary", use_container_width=True):
    picks = _cargar_candidatos_combinados()

    if not picks:
        st.warning("No hay picks activos de alta probabilidad (≥ 66%) disponibles para hoy o próximos días en NBA/NFL. Ejecuta primero la actualización de los bots.")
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

            detalle_html = f"<br><i>{p['detalle']}</i>" if p["detalle"] else ""
            st.markdown(
                f"""
                <div class="pick-card">
                    <div class="pick-title">{idx}. {p['icono']} [{p['deporte']}] {p['pick']}</div>
                    <div class="pick-meta">
                        <b>{p['partido']}</b> ({p['fecha']}) · {p['tipo']} ·
                        Probabilidad: <span class="pick-prob">{p['prob']:.1f}%</span>{detalle_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        m1, m2, m3 = st.columns(3)
        m1.metric("Selecciones", f"{len(picks)} / 4")
        m2.metric("Prob. Combinada Est.", f"{prob_combinada * 100:.1f}%")
        m3.metric("Cuota Aprox. Parlay", f"{momio_total:.2f}x" if tiene_todos_momios else "Variable")

st.divider()
st.info("💡 Sistemas en línea y listos para ejecutar simulaciones.")
