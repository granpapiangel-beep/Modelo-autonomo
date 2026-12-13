from datetime import datetime, timezone, timedelta
import json
import logging
import os
import re
import unicodedata
import numpy as np
import pandas as pd
import requests

from context_factors_nfl import evaluar_factores_contextuales_nfl
from sync_jugadores_nfl import sincronizar_jugadores_nfl, ARCHIVO_JUGADORES_NFL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

ARCHIVO_HISTORIAL = "historial_evaluaciones_nfl.csv"
ARCHIVO_LESIONES = "alertas_lesiones_nfl.json"
ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"

TIERS_BASE_EQUIPOS = {
    "Ravens": 25.0, "49ers": 24.0, "Lions": 26.0, "Bills": 25.5, "Dolphins": 22.0,
    "Cowboys": 22.0, "Eagles": 24.5, "Chiefs": 24.0, "Rams": 23.0, "Texans": 23.0,
    "Packers": 24.0, "Bengals": 23.5, "Browns": 19.0, "Saints": 20.5, "Bears": 21.5,
    "Colts": 21.0, "Jaguars": 20.0, "Buccaneers": 23.0, "Seahawks": 22.0, "Falcons": 21.5,
    "Chargers": 22.0, "Vikings": 23.5, "Raiders": 18.5, "Broncos": 21.0, "Cardinals": 21.5,
    "Commanders": 23.5, "Steelers": 21.5, "Titans": 18.0, "Giants": 17.0, "Jets": 18.5,
    "Patriots": 17.5, "Panthers": 17.0
}

ESTADIOS_TECHADOS = {
    "Falcons", "Saints", "Vikings", "Lions", "Cowboys",
    "Texans", "Colts", "Cardinals", "Rams", "Chargers", "Raiders"
}

# Coordenadas exactas (lat, lon) de los 21 estadios NFL al aire libre para Open-Meteo
COORDENADAS_ESTADIOS_NFL = {
    "Ravens": (39.2780, -76.6227),
    "Bills": (42.7738, -78.7870),
    "Bengals": (39.0955, -84.5161),
    "Browns": (41.5061, -81.6995),
    "Broncos": (39.7439, -105.0201),
    "Jaguars": (30.3239, -81.6373),
    "Chiefs": (39.0489, -94.4839),
    "Dolphins": (25.9580, -80.2389),
    "Patriots": (42.0909, -71.2643),
    "Jets": (40.8128, -74.0742),
    "Giants": (40.8128, -74.0742),
    "Steelers": (40.4468, -80.0158),
    "Titans": (36.1665, -86.7713),
    "Bears": (41.8623, -87.6167),
    "Packers": (44.5013, -88.0622),
    "Panthers": (35.2258, -80.8528),
    "Eagles": (39.9008, -75.1675),
    "49ers": (37.4032, -121.9698),
    "Seahawks": (47.5952, -122.3316),
    "Buccaneers": (27.9759, -82.5033),
    "Commanders": (38.9076, -76.8645),
}


def normalizar_texto(texto):
    if not isinstance(texto, str):
        return ""
    return ''.join(c for c in unicodedata.normalize('NFD', texto) if unicodedata.category(c) != 'Mn').lower().strip()


def pedido_espn(url, timeout=10, max_retries=3):
    for _ in range(max_retries):
        try:
            resp = requests.get(url, timeout=timeout)
            if resp.status_code == 200:
                return resp
        except Exception:
            pass
    return None


def traducir_motivo_lesion(motivo):
    if not isinstance(motivo, str) or not motivo.strip():
        return "No especificado"
    m_lower = motivo.lower().strip()
    diccionario = {
        "knee": "Lesión de rodilla",
        "ankle": "Lesión de tobillo",
        "hamstring": "Isquiotibiales",
        "shoulder": "Lesión de hombro",
        "concussion": "Protocolo de conmoción",
        "back": "Dolor de espalda",
        "foot": "Lesión de pie",
        "hip": "Molestia en cadera",
        "groin": "Lesión en la ingle",
        "calf": "Pantorrilla",
        "quad": "Cuádriceps",
        "rib": "Costillas",
        "wrist": "Muñeca",
        "hand": "Mano",
        "elbow": "Codo",
        "neck": "Cuello",
        "achilles": "Talón de Aquiles",
        "illness": "Enfermedad",
        "rest": "Descanso",
        "pectoral": "Pectoral",
        "toe": "Dedo del pie",
        "thumb": "Pulgar",
        "not specified": "No especificado",
    }
    for eng, esp in diccionario.items():
        if eng in m_lower:
            return esp
    return motivo.strip()


# ==============================================================================
# 1. ESTADÍSTICAS REALES DE EQUIPOS (ÚLTIMAS 5 SEMANAS DESDE ESPN)
# ==============================================================================
def obtener_stats_reales_equipos_nfl(dias_atras=35):
    logging.info("📐 Calculando promedios reales ofensivos y defensivos NFL (últimas 5 semanas)...")
    tz_mexico = timezone(timedelta(hours=-6))
    hoy = datetime.now(tz_mexico).date()

    historial = {}
    for d in range(1, dias_atras + 1):
        fecha_api = (hoy - timedelta(days=d)).strftime("%Y%m%d")
        resp = pedido_espn(f"{ESPN_BASE}/scoreboard?dates={fecha_api}")
        if not resp:
            continue

        for event in resp.json().get("events", []):
            comps = event.get("competitions", [])
            if not comps or not comps[0].get("status", {}).get("type", {}).get("completed", False):
                continue

            competitors = comps[0].get("competitors", [])
            if len(competitors) < 2:
                continue

            equipos = []
            for c in competitors:
                nombre = c.get("team", {}).get("name", "")
                try:
                    pts = float(c.get("score", 0))
                except ValueError:
                    pts = 0.0
                equipos.append((nombre, pts))

            if len(equipos) == 2:
                (eq_a, pts_a), (eq_b, pts_b) = equipos
                historial.setdefault(eq_a, {"anotados": [], "recibidos": []})
                historial.setdefault(eq_b, {"anotados": [], "recibidos": []})
                historial[eq_a]["anotados"].append(pts_a)
                historial[eq_a]["recibidos"].append(pts_b)
                historial[eq_b]["anotados"].append(pts_b)
                historial[eq_b]["recibidos"].append(pts_a)

    stats_reales = {}
    for eq, datos in historial.items():
        if datos["anotados"]:
            stats_reales[eq] = {
                "off": float(np.mean(datos["anotados"][:5])),
                "def": float(np.mean(datos["recibidos"][:5])),
            }

    logging.info(f"📊 Estadísticas reales cargadas para {len(stats_reales)} equipos NFL.")
    return stats_reales


# ==============================================================================
# 2. ACTUALIZACIÓN DE RESULTADOS REALES Y AUTO-AJUSTE
# ==============================================================================
def actualizar_resultados_historicos_nfl():
    if not os.path.exists(ARCHIVO_HISTORIAL):
        return
    try:
        df_hist = pd.read_csv(ARCHIVO_HISTORIAL)
        if df_hist.empty:
            return

        if "Puntaje_Local_Real" not in df_hist.columns:
            df_hist["Puntaje_Local_Real"] = np.nan
            df_hist["Puntaje_Visita_Real"] = np.nan
        if "Evaluado" not in df_hist.columns:
            df_hist["Evaluado"] = False
        else:
            df_hist["Evaluado"] = df_hist["Evaluado"].astype("boolean").fillna(False).astype(bool)

        for idx, row in df_hist.iterrows():
            if bool(row.get("Evaluado", False)) and pd.notna(row.get("Puntaje_Local_Real")):
                continue

            fecha_str = str(row.get("Fecha", ""))
            local = row.get("home_team", "")
            if not fecha_str or not local:
                continue

            fecha_api = fecha_str.replace("-", "")
            resp = pedido_espn(f"{ESPN_BASE}/scoreboard?dates={fecha_api}")
            if not resp:
                continue

            for event in resp.json().get("events", []):
                comps = event.get("competitions", [])
                if not comps or not comps[0].get("status", {}).get("type", {}).get("completed", False):
                    continue

                loc_name, pts_l, pts_v = "", 0, 0
                for comp in comps[0].get("competitors", []):
                    nombre = comp.get("team", {}).get("name", "")
                    score = int(comp.get("score", 0))
                    if comp.get("homeAway") == "home":
                        loc_name, pts_l = nombre, score
                    else:
                        pts_v = score

                if normalizar_texto(local) in normalizar_texto(loc_name):
                    df_hist.at[idx, "Puntaje_Local_Real"] = pts_l
                    df_hist.at[idx, "Puntaje_Visita_Real"] = pts_v
                    df_hist.at[idx, "Evaluado"] = True
                    break

        df_hist.to_csv(ARCHIVO_HISTORIAL, index=False)
        logging.info("✅ Resultados reales de la NFL actualizados en el historial.")
    except Exception as e:
        logging.warning(f"Error actualizando resultados históricos: {e}")


def aprender_de_errores_nfl():
    memoria = {
        "sesgo_equipos": {},
        "ventaja_local": 2.0,
        "std_margen": 13.5,
        "std_total": 10.5
    }

    if not os.path.exists(ARCHIVO_HISTORIAL):
        return memoria

    try:
        df = pd.read_csv(ARCHIVO_HISTORIAL)
        eval_df = df[df.get("Puntaje_Local_Real").notna() & df.get("Puntaje_Visita_Real").notna()].copy()
        if len(eval_df) < 5:
            return memoria

        errores_total, errores_margen = [], []
        errores_por_equipo = {}

        for _, row in eval_df.tail(60).iterrows():
            loc = row.get("home_team", "")
            vis = row.get("away_team", "")
            real_l = float(row["Puntaje_Local_Real"])
            real_v = float(row["Puntaje_Visita_Real"])
            real_total = real_l + real_v
            real_margen = real_l - real_v

            sim_total = float(row.get("Promedio_Simulado", real_total))
            errores_total.append(real_total - sim_total)

            if "Proy_Local" in row and pd.notna(row["Proy_Local"]):
                proy_l = float(row["Proy_Local"])
                proy_v = float(row["Proy_Visita"])
                errores_margen.append(real_margen - (proy_l - proy_v))
                errores_por_equipo.setdefault(loc, []).append(real_l - proy_l)
                errores_por_equipo.setdefault(vis, []).append(real_v - proy_v)

        if len(errores_total) >= 5:
            memoria["std_total"] = float(np.clip(np.std(errores_total), 8.5, 14.5))
        if len(errores_margen) >= 5:
            memoria["ventaja_local"] = float(np.clip(np.mean(errores_margen), 1.0, 3.5))
            memoria["std_margen"] = float(np.clip(np.std(errores_margen), 10.5, 16.5))

        for eq, errs in errores_por_equipo.items():
            if len(errs) >= 2:
                memoria["sesgo_equipos"][eq] = float(np.clip(np.mean(errs) * 0.35, -4.5, 4.5))

        logging.info(f"🧠 Aprendizaje NFL aplicado: Localía={memoria['ventaja_local']:+.1f} | Sesgos={len(memoria['sesgo_equipos'])} equipos.")
    except Exception as e:
        logging.warning(f"Error en módulo de aprendizaje NFL: {e}")

    return memoria


# ==============================================================================
# 3. CONEXIÓN A GEMINI (NLP NFL)
# ==============================================================================
def analizar_contexto_gemini_nfl(partidos, alertas):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or not partidos:
        logging.warning("⚠️ GEMINI_API_KEY vacía o sin partidos para analizar.")
        return {}

    resumen_juegos = [
        f"{p['local']} vs {p['visitante']} (Vegas spread local: {p['spread_local']:+.1f}, Total: {p['linea']}, Viento: {p['viento_efectivo']} mph, Techado: {p['es_techado']})"
        for p in partidos
    ]
    alertas_clave = [a for a in alertas if a.get("posicion") in {"QB", "RB", "WR", "TE"}][:30]

    prompt = (
        "Eres un analista cuantitativo de la NFL. Para cada partido listado, da un resumen táctico breve (máx 18 palabras) "
        "y un ajuste ofensivo conservador entre -2.5 y +2.5 puntos si hay factor clave.\n"
        "Responde SOLO en JSON válido con la estructura:\n"
        '{"Local vs Visitante": {"ajuste_local": 0.0, "ajuste_visita": 0.0, "resumen": "texto"}}\n'
        f"Partidos:\n" + "\n".join(resumen_juegos) + "\n"
        f"Lesiones ofensivas clave: {json.dumps(alertas_clave, ensure_ascii=False)}"
    )

    modelos = ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"]
    for modelo in modelos:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{modelo}:generateContent?key={api_key}"
            resp = requests.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=25
            )
            if resp.status_code == 200:
                texto = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                texto = re.sub(r"^```json\s*|\s*```$", "", texto.strip(), flags=re.IGNORECASE)
                data = json.loads(texto)
                logging.info(f"✅ Capa NLP NFL completada usando {modelo}.")
                return data
            else:
                logging.warning(f"⏳ {modelo} respondió HTTP {resp.status_code}. Probando siguiente modelo...")
        except Exception as e:
            logging.warning(f"Gemini NLP NFL ({modelo}) error: {e}")
    return {}


# ==============================================================================
# 4. PICKS DE JUGADORES CON LÓGICA CLIMÁTICA Y FILTRO DE LESIONADOS
# ==============================================================================
def generar_picks_jugadores_nfl(
    equipo_local,
    equipo_visita,
    es_techado,
    viento_mph,
    alerta_clima,
    jugadores_fuera=None,
    jugadores_duda=None,
):
    if not os.path.exists(ARCHIVO_JUGADORES_NFL):
        return "Sin base de jugadores aún (ejecuta sync_jugadores_nfl.py)."

    try:
        df = pd.read_csv(ARCHIVO_JUGADORES_NFL, encoding="utf-8-sig")
        if df.empty:
            return "Sin registros recientes de jugadores."
    except Exception:
        return "Error leyendo base de jugadores."

    fuera_set = jugadores_fuera or set()
    duda_set = jugadores_duda or set()
    mal_clima = (not es_techado) and (alerta_clima or viento_mph >= 15.0)
    picks = []

    for eq in [equipo_local, equipo_visita]:
        df_eq = df[df["Equipo"].apply(lambda x: normalizar_texto(eq) in normalizar_texto(str(x)))].copy()
        if df_eq.empty:
            continue

        # Excluimos jugadores confirmados OUT / DOUBTFUL / IR
        df_eq["jug_norm"] = df_eq["Jugador"].apply(normalizar_texto)
        df_eq = df_eq[~df_eq["jug_norm"].isin(fuera_set)]
        if df_eq.empty:
            continue

        # Identificamos QBs del equipo para no ponerlos como RB1
        qbs_equipo = set(df_eq[df_eq["Categoria"] == "passing"]["jug_norm"].unique())

        # Top RB1 (Ataque terrestre, excluyendo QBs)
        df_rush = df_eq[(df_eq["Categoria"] == "rushing") & (~df_eq["jug_norm"].isin(qbs_equipo))]
        rb_info = None
        if not df_rush.empty:
            grp_rb = df_rush.groupby("Jugador").agg(yds=("Yardas", "mean"), td=("TD", "mean"), car=("Acarreos", "mean")).sort_values("yds", ascending=False)
            if not grp_rb.empty and grp_rb.iloc[0]["yds"] >= 35:
                rb_nom = grp_rb.index[0]
                rb_row = grp_rb.iloc[0]
                tag_q = " ⚠️ <i>(Cuestionable)</i>" if normalizar_texto(rb_nom) in duda_set else ""
                rb_info = f"🏃 <b>{eq} (RB1): {rb_nom}</b>{tag_q} — Prom. {rb_row['yds']:.0f} yds tierra | {rb_row['car']:.1f} acarreos | {rb_row['td']:.2f} TD/j"

        # Top QB1 (Pase)
        df_pass = df_eq[df_eq["Categoria"] == "passing"]
        qb_info = None
        if not df_pass.empty:
            grp_qb = df_pass.groupby("Jugador").agg(yds=("Yardas", "mean"), td=("TD", "mean")).sort_values("yds", ascending=False)
            if not grp_qb.empty and grp_qb.iloc[0]["yds"] >= 140:
                qb_nom = grp_qb.index[0]
                qb_row = grp_qb.iloc[0]
                tag_q = " ⚠️ <i>(Cuestionable)</i>" if normalizar_texto(qb_nom) in duda_set else ""
                qb_info = f"🎯 <b>{eq} (QB1): {qb_nom}</b>{tag_q} — Prom. {qb_row['yds']:.0f} yds pase | {qb_row['td']:.2f} TD/j"

        # Receptor favorito del QB (por Targets)
        df_rec = df_eq[df_eq["Categoria"] == "receiving"]
        wr_info = None
        if not df_rec.empty:
            grp_wr = df_rec.groupby("Jugador").agg(tgts=("Targets", "mean"), yds=("Yardas", "mean"), td=("TD", "mean")).sort_values(["tgts", "yds"], ascending=False)
            if not grp_wr.empty and grp_wr.iloc[0]["tgts"] >= 4:
                wr_nom = grp_wr.index[0]
                wr_row = grp_wr.iloc[0]
                tag_q = " ⚠️ <i>(Cuestionable)</i>" if normalizar_texto(wr_nom) in duda_set else ""
                wr_info = f"🙌 <b>{eq} (Obj. #1): {wr_nom}</b>{tag_q} — {wr_row['tgts']:.1f} targets/j | {wr_row['yds']:.0f} yds | {wr_row['td']:.2f} TD/j"

        if mal_clima:
            if rb_info:
                picks.append(rb_info + " <i>[Prioridad por mal clima]</i>")
        else:
            if qb_info:
                picks.append(qb_info)
            if wr_info:
                picks.append(wr_info)
            if rb_info:
                picks.append(rb_info)

    if mal_clima:
        picks.insert(0, "🌬️ <b>Estrategia Climática:</b> Viento/clima adverso detectado -> Se prioriza <b>ataque terrestre (RB)</b> y se bloquean picks aéreos.")

    return "<br>".join(picks) if picks else "Sin promedios suficientes de jugadores activos para este encuentro."


# ==============================================================================
# 5. MOTOR MATEMÁTICO, CLIMA OPEN-METEO, LESIONES COMPLETAS Y CARTELERA NFL
# ==============================================================================
def proyectar_gauss_legendre_nfl(off_loc, def_loc, off_vis, def_vis, memoria, local, visitante):
    nodos, pesos = np.polynomial.legendre.leggauss(3)
    media_liga = 22.5

    off_loc += memoria["sesgo_equipos"].get(local, 0.0)
    off_vis += memoria["sesgo_equipos"].get(visitante, 0.0)

    esp_loc_base = (off_loc + def_vis) / 2.0
    esp_vis_base = (off_vis + def_loc) / 2.0
    base_puntos = esp_loc_base + esp_vis_base

    empuje_ofensivo = ((off_loc - media_liga) + (off_vis - media_liga)) / 2.0
    permeabilidad_def = ((def_loc - media_liga) + (def_vis - media_liga)) / 2.0

    valores_f = [base_puntos + (empuje_ofensivo + permeabilidad_def) * (1.0 + 0.5 * x) for x in nodos]
    total_gauss = float(np.sum(pesos * np.array(valores_f)) / 2.0)
    ratio_loc = esp_loc_base / max(base_puntos, 1.0)

    return total_gauss * ratio_loc, total_gauss * (1.0 - ratio_loc)


def obtener_viento_open_meteo(local_team, event_date_iso):
    """Consulta Open-Meteo (gratis, sin API key) para la hora exacta del kickoff en estadios al aire libre."""
    coords = COORDENADAS_ESTADIOS_NFL.get(local_team)
    if not coords or not event_date_iso:
        return None

    lat, lon = coords
    try:
        dt_utc = datetime.fromisoformat(str(event_date_iso).replace("Z", "+00:00"))
        fecha_dia = dt_utc.strftime("%Y-%m-%d")
        hora_objetivo = dt_utc.strftime("%Y-%m-%dT%H:00")

        url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            f"&hourly=wind_speed_10m,wind_gusts_10m"
            f"&wind_speed_unit=mph&timezone=UTC"
            f"&start_date={fecha_dia}&end_date={fecha_dia}"
        )
        resp = requests.get(url, timeout=8)
        if resp.status_code != 200:
            return None

        hourly = resp.json().get("hourly", {})
        tiempos = hourly.get("time", [])
        vientos = hourly.get("wind_speed_10m", [])
        rachas = hourly.get("wind_gusts_10m", [])

        if hora_objetivo in tiempos:
            idx = tiempos.index(hora_objetivo)
            v_sostenido = float(vientos[idx]) if idx < len(vientos) and vientos[idx] is not None else 0.0
            v_racha = float(rachas[idx]) if idx < len(rachas) and rachas[idx] is not None else 0.0
            # Viento efectivo: el mayor entre viento sostenido y 75% de la racha máxima
            return round(max(v_sostenido, v_racha * 0.75), 1)
    except Exception as e:
        logging.warning(f"Open-Meteo no disponible para {local_team}: {e}")
    return None


def extraer_clima_y_estadio_nfl(event, comp_data, summary_json, local_team):
    venue_comp = comp_data.get("venue", {}) or {}
    game_info = summary_json.get("gameInfo", {}) if isinstance(summary_json, dict) else {}
    venue_sum = game_info.get("venue", {}) or {}

    weather_ev = event.get("weather", {}) or {}
    weather_sum = game_info.get("weather", {}) or {}

    desc_clima = f"{weather_ev.get('displayValue', '')} {weather_sum.get('displayValue', '')}".lower()

    es_techado = bool(
        venue_comp.get("indoor", False)
        or venue_sum.get("indoor", False)
        or "indoor" in desc_clima
        or "dome" in desc_clima
        or local_team in ESTADIOS_TECHADOS
    )

    if es_techado:
        return True, 0.0

    # 1. Fuente principal: Open-Meteo (precisión por hora y estadio)
    viento_om = obtener_viento_open_meteo(local_team, event.get("date"))
    if viento_om is not None:
        return False, viento_om

    # 2. Respaldo: ESPN
    viento_mph = 0.0
    for fuente in (weather_sum, weather_ev):
        for clave in ("gust", "wind"):
            val = fuente.get(clave)
            if val is not None:
                try:
                    viento_mph = max(viento_mph, float(val))
                except (TypeError, ValueError):
                    pass

    if viento_mph == 0.0:
        wind_match = re.search(r'(\d+(?:\.\d+)?)\s*mph', desc_clima)
        if wind_match:
            viento_mph = float(wind_match.group(1))

    return False, round(viento_mph, 1)


def detectar_lesiones_nfl(summary_json, equipo):
    qb_out = False
    bajas_skill = 0
    jugadores_fuera = set()
    jugadores_duda = set()
    alertas = []
    vistos = set()

    if isinstance(summary_json, dict):
        for team_inj in summary_json.get("injuries", []):
            team_name = team_inj.get("team", {}).get("displayName", "")
            if normalizar_texto(equipo) not in normalizar_texto(team_name):
                continue

            for inj in team_inj.get("injuries", []):
                status_raw = str(inj.get("status", "")).upper().strip()
                es_fuera = any(k in status_raw for k in ("OUT", "DOUBTFUL", "INJURED RESERVE", "IR"))
                es_duda = "QUESTIONABLE" in status_raw
                if not (es_fuera or es_duda):
                    continue

                athlete = inj.get("athlete", {}) or {}
                jugador = str(athlete.get("displayName", "")).strip()
                if not jugador:
                    continue
                jug_norm = normalizar_texto(jugador)
                if jug_norm in vistos:
                    continue
                vistos.add(jug_norm)

                posicion = str(athlete.get("position", {}).get("abbreviation", "N/A")).upper()
                details = inj.get("details", {}) or {}
                motivo_raw = details.get("detail") or details.get("type") or inj.get("shortComment") or "No especificado"
                motivo = traducir_motivo_lesion(str(motivo_raw))

                if es_fuera:
                    jugadores_fuera.add(jug_norm)
                    if posicion == "QB":
                        qb_out = True
                        impacto = "CRÍTICO (-18% Ofensiva)"
                    elif posicion in {"RB", "WR", "TE"}:
                        bajas_skill += 1
                        impacto = "ALTO (-5% Ofensiva)"
                    else:
                        impacto = "Baja confirmada"
                else:
                    jugadores_duda.add(jug_norm)
                    impacto = "En duda (monitorear)"

                alertas.append({
                    "jugador": jugador,
                    "equipo": equipo,
                    "posicion": posicion,
                    "estatus": status_raw,
                    "motivo": motivo,
                    "impacto_simulador": impacto,
                })

    return qb_out, bajas_skill, jugadores_fuera, jugadores_duda, alertas


def obtener_cartelera_nfl(stats_reales, dias_adelante=4):
    partidos = []
    hoy_dt = datetime.now(timezone(timedelta(hours=-6))).date()
    todas_las_alertas = []

    for offset in range(dias_adelante):
        fecha_obj = hoy_dt + timedelta(days=offset)
        resp = pedido_espn(f"{ESPN_BASE}/scoreboard?dates={fecha_obj.strftime('%Y%m%d')}")
        if not resp:
            continue

        for event in resp.json().get("events", []):
            event_id = event.get("id")
            comp_data = event.get("competitions", [{}])[0]

            local_team, visitante_team = None, None
            for comp in comp_data.get("competitors", []):
                nombre = comp.get("team", {}).get("name", "")
                if comp.get("homeAway") == "home":
                    local_team = nombre
                else:
                    visitante_team = nombre

            if not local_team or not visitante_team:
                continue

            sum_resp = pedido_espn(f"{ESPN_BASE}/summary?event={event_id}")
            summary_json = sum_resp.json() if sum_resp else {}

            es_techado, viento_mph = extraer_clima_y_estadio_nfl(event, comp_data, summary_json, local_team)
            qb_out_loc, skill_loc, fuera_loc, duda_loc, al_loc = detectar_lesiones_nfl(summary_json, local_team)
            qb_out_vis, skill_vis, fuera_vis, duda_vis, al_vis = detectar_lesiones_nfl(summary_json, visitante_team)
            todas_las_alertas.extend(al_loc + al_vis)

            ajustes = evaluar_factores_contextuales_nfl(
                local_team, visitante_team,
                es_techado=es_techado, viento_mph=viento_mph,
                qb_out_local=qb_out_loc, qb_out_visita=qb_out_vis
            )

            mult_skill_loc = max(0.90, 1.0 - (0.05 * skill_loc))
            mult_skill_vis = max(0.90, 1.0 - (0.05 * skill_vis))

            base_loc = stats_reales.get(local_team, {"off": TIERS_BASE_EQUIPOS.get(local_team, 22.0), "def": 22.0})
            base_vis = stats_reales.get(visitante_team, {"off": TIERS_BASE_EQUIPOS.get(visitante_team, 22.0), "def": 22.0})

            off_loc = base_loc["off"] * ajustes["factor_local"] * mult_skill_loc
            off_vis = base_vis["off"] * ajustes["factor_visita"] * mult_skill_vis

            linea_apuesta, spread_local, tiene_odds = 44.5, 0.0, False
            if comp_data.get("odds"):
                o0 = comp_data.get("odds")[0]
                if o0.get("overUnder"):
                    linea_apuesta = float(o0.get("overUnder"))
                    tiene_odds = True
                if o0.get("spread"):
                    spread_local = float(o0.get("spread"))
                    if o0.get("homeTeamOdds", {}).get("favorite") and spread_local > 0:
                        spread_local = -spread_local

            partidos.append({
                "fecha": fecha_obj.strftime("%Y-%m-%d"),
                "local": local_team,
                "visitante": visitante_team,
                "off_loc": off_loc,
                "def_loc": base_loc["def"],
                "off_vis": off_vis,
                "def_vis": base_vis["def"],
                "linea": linea_apuesta,
                "spread_local": spread_local,
                "es_techado": es_techado,
                "viento_efectivo": viento_mph,
                "home_qb_out": 1 if qb_out_loc else 0,
                "away_qb_out": 1 if qb_out_vis else 0,
                "jugadores_fuera": fuera_loc | fuera_vis,
                "jugadores_duda": duda_loc | duda_vis,
                "tiene_odds": tiene_odds,
                "nota_contexto": ajustes["nota_analitica"],
                "alerta_clima": ajustes["clima_extremo"]
            })

    nlp_data = analizar_contexto_gemini_nfl(partidos, todas_las_alertas)
    for p in partidos:
        llave = f"{p['local']} vs {p['visitante']}"
        info = nlp_data.get(llave, {})
        p["off_loc"] = max(10.0, p["off_loc"] + float(info.get("ajuste_local", 0.0)))
        p["off_vis"] = max(10.0, p["off_vis"] + float(info.get("ajuste_visita", 0.0)))
        p["nlp_resumen"] = info.get("resumen", "")

    with open(ARCHIVO_LESIONES, "w", encoding="utf-8") as f:
        json.dump(
            {
                "ultima_actualizacion": datetime.now(timezone(timedelta(hours=-6))).strftime("%Y-%m-%d %H:%M UTC-6"),
                "mensaje_general": "🏥 Reporte médico NFL actualizado.",
                "alertas_criticas": todas_las_alertas
            },
            f,
            ensure_ascii=False,
            indent=4
        )
    return partidos


def generar_recomendacion_nfl(local, visitante, margen_proy, prom_simulado, linea, spread_loc, alerta_clima, nota_contexto, nlp_resumen=""):
    lineas = [f"• <b>Análisis:</b> Modelo proyecta {local if margen_proy > 0 else visitante} por {abs(margen_proy):.1f} pts."]
    if nota_contexto:
        lineas.append(f"• <b>Contexto NFL:</b> {nota_contexto}")
    if nlp_resumen:
        lineas.append(f"📰 <b>Gemini NLP:</b> <i>{nlp_resumen}</i>")

    if alerta_clima:
        lineas.append(f"🎯 <b>Apuesta Recomendada (Totales):</b> <b>Bajas (Under) de {linea}</b> [Clima severo impactará ofensivas]")
        return "<br>".join(lineas)

    if spread_loc < 0:
        fav, dog, spread_fav, margen_fav = local, visitante, spread_loc, margen_proy
    else:
        fav, dog, spread_fav, margen_fav = visitante, local, -spread_loc, -margen_proy

    diferencia_vegas = abs(margen_fav - abs(spread_fav))
    if spread_fav <= -6.5 and margen_fav < 0 and diferencia_vegas >= 6.0:
        lineas.append(
            f"🛑 <b>Veredicto Lado (Filtro de Humildad):</b> Divergencia extrema contra Las Vegas ({fav} {spread_fav:+.1f}). Posible trampa del mercado. <i>Evitar lado.</i>"
        )
    elif margen_fav > abs(spread_fav) + 2.5:
        lineas.append(f"🎯 <b>Apuesta Recomendada (Spread):</b> <b>{fav} ({spread_fav:+.1f})</b> [Ventaja matemática]")
    elif margen_fav < abs(spread_fav) - 2.0 and spread_fav != 0.0:
        lineas.append(f"🎯 <b>Apuesta Recomendada (Underdog):</b> <b>{dog} (+{abs(spread_fav):.1f})</b> [Protección valiosa de Vegas]")
    else:
        if prom_simulado > linea + 3.5:
            lineas.append(f"🎯 <b>Alternativa Totales:</b> <b>Altas (Over) {linea}</b> [Proyección: {prom_simulado:.1f}]")
        elif prom_simulado < linea - 3.5:
            lineas.append(f"🎯 <b>Alternativa Totales:</b> <b>Bajas (Under) {linea}</b> [Proyección: {prom_simulado:.1f}]")
        else:
            lineas.append("🛑 <b>Veredicto:</b> Líneas ajustadas. <i>Evitar lado.</i>")

    return "<br>".join(lineas)


def simular_partido_nfl(p, memoria):
    proy_loc_base, proy_vis_base = proyectar_gauss_legendre_nfl(
        p["off_loc"], p["def_loc"], p["off_vis"], p["def_vis"], memoria, p["local"], p["visitante"]
    )

    n_sims = 2000
    puntos_loc_sim = np.clip(np.random.normal(proy_loc_base + memoria["ventaja_local"], 7.5, n_sims), 0, 55)
    puntos_vis_sim = np.clip(np.random.normal(proy_vis_base, 7.5, n_sims), 0, 55)

    promedio_simulado = float(np.mean(puntos_loc_sim + puntos_vis_sim))
    margen_proyectado = float(np.mean(puntos_loc_sim - puntos_vis_sim))

    prob_loc = float(np.sum(puntos_loc_sim > puntos_vis_sim) / n_sims)
    pred_ganador = p["local"] if prob_loc >= 0.5 else p["visitante"]

    recomendacion = generar_recomendacion_nfl(
        p["local"], p["visitante"], margen_proyectado, promedio_simulado,
        p["linea"], p["spread_local"], p["alerta_clima"], p["nota_contexto"], p.get("nlp_resumen", "")
    )

    picks_jugadores = generar_picks_jugadores_nfl(
        p["local"],
        p["visitante"],
        p["es_techado"],
        p["viento_efectivo"],
        p["alerta_clima"],
        jugadores_fuera=p.get("jugadores_fuera"),
        jugadores_duda=p.get("jugadores_duda"),
    )

    return {
        "Fecha": p["fecha"],
        "home_team": p["local"],
        "away_team": p["visitante"],
        "Pred_Ganador": pred_ganador,
        "Prob_Ganador_Pct": round(max(prob_loc, 1 - prob_loc) * 100.0, 1),
        "spread_line": p["spread_local"],
        "total_line": p["linea"],
        "Promedio_Simulado": round(promedio_simulado, 1),
        "Proy_Local": round(proy_loc_base + memoria["ventaja_local"], 1),
        "Proy_Visita": round(proy_vis_base, 1),
        "es_techado": p["es_techado"],
        "viento_efectivo": p["viento_efectivo"],
        "home_qb_out": p["home_qb_out"],
        "away_qb_out": p["away_qb_out"],
        "Recomendacion_Autonoma": recomendacion,
        "Picks_Jugadores": picks_jugadores,
    }


if __name__ == "__main__":
    logging.info("🏈 Iniciando bot predictivo NFL (Datos Reales + Open-Meteo + Humildad + Gemini + Lesionados)...")
    sincronizar_jugadores_nfl(dias_atras=35)
    actualizar_resultados_historicos_nfl()
    memoria_aprendida = aprender_de_errores_nfl()
    stats_reales = obtener_stats_reales_equipos_nfl(dias_atras=35)

    partidos = obtener_cartelera_nfl(stats_reales, dias_adelante=4)
    if partidos:
        resultados = [simular_partido_nfl(p, memoria_aprendida) for p in partidos]
        df_new = pd.DataFrame(resultados)

        if os.path.exists(ARCHIVO_HISTORIAL):
            try:
                df_existing = pd.read_csv(ARCHIVO_HISTORIAL)
                if not df_existing.empty:
                    df_merged = pd.concat([df_existing, df_new], ignore_index=True)
                    df_merged = df_merged.drop_duplicates(subset=["Fecha", "home_team", "away_team"], keep="last")
                    df_merged.to_csv(ARCHIVO_HISTORIAL, index=False)
                else:
                    df_new.to_csv(ARCHIVO_HISTORIAL, index=False)
            except Exception:
                df_new.to_csv(ARCHIVO_HISTORIAL, index=False)
        else:
            df_new.to_csv(ARCHIVO_HISTORIAL, index=False)

        logging.info("✨ Pronósticos NFL, clima Open-Meteo, lesiones y picks de jugadores generados con éxito.")
    else:
        logging.warning("No se encontraron partidos NFL programados.")
