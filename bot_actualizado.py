from datetime import datetime, timezone, timedelta
import json
import logging
import os
import re
import time
import unicodedata
import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize
from scipy.stats import norm

from nlp_context import analizar_contexto_nlp_jornada
from sync_jugadores_nba import sincronizar_jugadores_nba, ARCHIVO_JUGADORES_NBA
from odds_api import (
    obtener_lineas_principales,
    buscar_linea_partido,
    obtener_player_props,
    evaluar_patrones_props_nba,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

ARCHIVO_HISTORIAL = "historial_evaluaciones_nba.csv"
ARCHIVO_TITULARES = "Titulares_NBA_Oficiales_30_Equipos(Puntajes Diarios).csv"
ARCHIVO_LESIONES = "alertas_lesiones.json"
PLAYOFFS_MODE = False

ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ESPN_STANDINGS_URL = "https://site.api.espn.com/apis/v2/sports/basketball/nba/standings"

# Respaldo de emergencia únicamente si falla la API de ESPN
TIERS_BASE_EQUIPOS = {
    "Celtics": 113.0, "Thunder": 113.0, "Cavaliers": 113.0, "Nuggets": 113.0, "Mavericks": 113.0,
    "Spurs": 113.0, "Bucks": 113.0, "76ers": 113.0, "Timberwolves": 113.0, "Knicks": 113.0,
    "Suns": 113.0, "Rockets": 113.0, "Lakers": 113.0, "Warriors": 113.0, "Kings": 113.0,
    "Magic": 113.0, "Pacers": 113.0, "Grizzlies": 113.0, "Pistons": 113.0, "Heat": 113.0,
    "Clippers": 113.0, "Pelicans": 113.0, "Hawks": 113.0, "Bulls": 113.0, "Raptors": 113.0,
    "Jazz": 113.0, "Hornets": 113.0, "Blazers": 113.0, "Trail Blazers": 113.0, "Wizards": 113.0,
    "Nets": 113.0,
}

ALIAS_EQUIPOS = {
    "boston celtics": "Celtics", "celtics": "Celtics",
    "okc thunder": "Thunder", "thunder": "Thunder",
    "cleveland cavaliers": "Cavaliers", "cavaliers": "Cavaliers",
    "denver nuggets": "Nuggets", "nuggets": "Nuggets",
    "dallas mavericks": "Mavericks", "mavericks": "Mavericks",
    "san antonio spurs": "Spurs", "spurs": "Spurs",
    "milwaukee bucks": "Bucks", "bucks": "Bucks",
    "philadelphia 76ers": "76ers", "76ers": "76ers",
    "minnesota timberwolves": "Timberwolves", "timberwolves": "Timberwolves",
    "new york knicks": "Knicks", "knicks": "Knicks",
    "phoenix suns": "Suns", "suns": "Suns",
    "houston rockets": "Rockets", "rockets": "Rockets",
    "los angeles lakers": "Lakers", "lakers": "Lakers",
    "golden state warriors": "Warriors", "warriors": "Warriors",
    "sacramento kings": "Kings", "kings": "Kings",
    "orlando magic": "Magic", "magic": "Magic",
    "indiana pacers": "Pacers", "pacers": "Pacers",
    "memphis grizzlies": "Grizzlies", "grizzlies": "Grizzlies",
    "detroit pistons": "Pistons", "pistons": "Pistons",
    "miami heat": "Heat", "heat": "Heat",
    "la clippers": "Clippers", "clippers": "Clippers",
    "new orleans pelicans": "Pelicans", "pelicans": "Pelicans",
    "atlanta hawks": "Hawks", "hawks": "Hawks",
    "chicago bulls": "Bulls", "bulls": "Bulls",
    "toronto raptors": "Raptors", "raptors": "Raptors",
    "utah jazz": "Jazz", "jazz": "Jazz",
    "charlotte hornets": "Hornets", "hornets": "Hornets",
    "portland trail blazers": "Trail Blazers", "trail blazers": "Trail Blazers",
    "blazers": "Blazers", "portland blazers": "Blazers",
    "washington wizards": "Wizards", "wizards": "Wizards",
    "brooklyn nets": "Nets", "nets": "Nets",
}


def normalizar_texto(texto):
    if not isinstance(texto, str):
        return ""
    return "".join(
        c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn"
    ).lower().strip()


def resolver_nombre_equipo(nombre_equipo):
    if not nombre_equipo:
        return ""
    clave = normalizar_texto(nombre_equipo)
    if clave in ALIAS_EQUIPOS:
        return ALIAS_EQUIPOS[clave]
    for alias, nombre_canonico in ALIAS_EQUIPOS.items():
        if alias in clave or clave in alias:
            return nombre_canonico
    return nombre_equipo


def americano_a_decimal(price_american, default=1.90):
    try:
        p = float(price_american)
        if p > 0:
            return round(1.0 + (p / 100.0), 2)
        if p < 0:
            return round(1.0 + (100.0 / abs(p)), 2)
    except Exception:
        pass
    return default


def estimar_momio_ajustado(momio_base, puntos_comprados):
    if puntos_comprados <= 0:
        return momio_base
    momio_est = momio_base - (puntos_comprados * 0.085)
    return round(max(1.08, momio_est), 2)


def estimar_momios_desde_spread(spread_equipo):
    if spread_equipo <= -13.5:
        return 1.08
    elif spread_equipo <= -10.5:
        return 1.15
    elif spread_equipo <= -8.0:
        return 1.28
    elif spread_equipo < 0:
        return round(max(1.32, 1.90 - abs(spread_equipo) * 0.075), 2)
    elif spread_equipo == 0:
        return 1.90
    else:
        return round(min(6.50, 1.90 + spread_equipo * 0.25), 2)


def _limpiar_url(url):
    u = str(url).strip()
    m = re.search(r"\((https?://[^)]+)\)", u)
    if m:
        return m.group(1)
    return u.replace("[", "").replace("]", "")


def pedido_espn(url, timeout=10, max_retries=3, backoff=1.0):
    url_limpia = _limpiar_url(url)
    last_error = None
    for intento in range(max_retries):
        try:
            resp = requests.get(url_limpia, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code in (429, 500, 502, 503, 504):
                last_error = RuntimeError(f"HTTP {resp.status_code} for {url_limpia}")
                if intento < max_retries - 1:
                    time.sleep(backoff * (2 ** intento))
                    continue
                return resp
            return resp
        except Exception as e:
            last_error = e
            if intento < max_retries - 1:
                time.sleep(backoff * (2 ** intento))
                continue
            logging.warning(f"Fallo en solicitud a ESPN ({url_limpia}): {e}")
            break
    if last_error:
        logging.warning(f"Último error de ESPN: {last_error}")
    return None


def traducir_motivo_lesion(motivo):
    if not isinstance(motivo, str):
        return "No especificado"
    m_lower = motivo.lower().strip()
    diccionario = {
        "soreness": "Molestia muscular",
        "strain": "Distensión muscular",
        "knee": "Lesión de rodilla",
        "ankle": "Lesión de tobillo",
        "bruise": "Contusión / Golpe",
        "illness": "Enfermedad / Indispuesto",
        "hamstring": "Molestia en isquiotibiales",
        "back": "Dolor de espalda",
        "shoulder": "Lesión de hombro",
        "rest": "Descanso programado",
        "concussion": "Protocolo de conmoción",
        "foot": "Lesión de pie",
        "wrist": "Lesión de muñeca",
        "hip": "Molestia en cadera",
        "inflammation": "Inflamación",
        "toe": "Lesión en el dedo del pie",
        "spasms": "Espasmos musculares",
        "sprain": "Esguince",
        "surgery": "Cirugía / Recuperación",
        "achilles": "Lesión en el talón de Aquiles",
        "elbow": "Lesión de codo",
        "hand": "Lesión de mano",
        "calf": "Molestia en pantorrilla",
        "not specified": "No especificado",
    }
    for eng, esp in diccionario.items():
        if eng in m_lower:
            return esp
    return motivo if motivo else "No especificado"


# ==============================================================================
# 1. PESO REAL DE EQUIPOS NBA (60% FORMA RECIENTE + 40% TEMPORADA COMPLETA)
# ==============================================================================
def extrapolacion_richardson(q_h, q_h2, p=2, max_delta=4.0):
    return float(0.60 * q_h + 0.40 * q_h2)


def obtener_standings_temporada_nba():
    """Descarga PPG y Puntos Permitidos de toda la temporada desde ESPN Standings."""
    resp = pedido_espn(ESPN_STANDINGS_URL, timeout=10, max_retries=3)
    if not resp or resp.status_code != 200:
        return {}

    temporada = {}
    try:
        data = resp.json()
        for conf in data.get("children", []):
            entries = conf.get("standings", {}).get("entries", [])
            for entry in entries:
                nombre = resolver_nombre_equipo(entry.get("team", {}).get("name", ""))
                if not nombre:
                    continue
                stats_map = {
                    s.get("name"): float(s.get("value", 0.0))
                    for s in entry.get("stats", [])
                    if s.get("value") is not None
                }
                ppg = stats_map.get("avgPointsFor")
                papg = stats_map.get("avgPointsAgainst")
                if ppg and papg and ppg > 80.0 and papg > 80.0:
                    temporada[nombre] = {"off": float(ppg), "def": float(papg)}
    except Exception as e:
        logging.warning(f"No se pudieron leer standings NBA de temporada: {e}")

    logging.info(f"🏆 Standings de temporada cargados para {len(temporada)} equipos NBA.")
    return temporada


def obtener_ventanas_richardson_espn(fuerzas_base, dias_atras=22):
    logging.info("📐 Calculando peso real NBA (60% forma reciente + 40% temporada completa)...")
    tz_mexico = timezone(timedelta(hours=-6))
    hoy = datetime.now(tz_mexico).date()

    stats_temporada = obtener_standings_temporada_nba()

    historial_equipos = {
        eq: {"anotados": [], "recibidos": [], "totales": []}
        for eq in TIERS_BASE_EQUIPOS.keys()
    }

    for d in range(1, dias_atras + 1):
        fecha_dt = hoy - timedelta(days=d)
        fecha_api = fecha_dt.strftime("%Y%m%d")
        url = f"{ESPN_BASE}/scoreboard?dates={fecha_api}"
        resp = pedido_espn(url, timeout=8, max_retries=2)
        if resp is None or resp.status_code != 200:
            continue

        for event in resp.json().get("events", []):
            comps = event.get("competitions", [])
            if not comps or not comps[0].get("status", {}).get("type", {}).get("completed", False):
                continue

            competitors = comps[0].get("competitors", [])
            if len(competitors) < 2:
                continue

            equipos_juego = []
            for comp in competitors:
                nombre = resolver_nombre_equipo(comp.get("team", {}).get("name", ""))
                try:
                    pts = float(comp.get("score", 0))
                except ValueError:
                    pts = 0.0
                equipos_juego.append((nombre, pts))

            if len(equipos_juego) == 2 and equipos_juego[0][1] > 0 and equipos_juego[1][1] > 0:
                eq_a, pts_a = equipos_juego[0]
                eq_b, pts_b = equipos_juego[1]
                total_juego = pts_a + pts_b
                if eq_a in historial_equipos:
                    historial_equipos[eq_a]["anotados"].append(pts_a)
                    historial_equipos[eq_a]["recibidos"].append(pts_b)
                    historial_equipos[eq_a]["totales"].append(total_juego)
                if eq_b in historial_equipos:
                    historial_equipos[eq_b]["anotados"].append(pts_b)
                    historial_equipos[eq_b]["recibidos"].append(pts_a)
                    historial_equipos[eq_b]["totales"].append(total_juego)

    ventanas = {}
    todos_los_puntajes = []

    for eq, datos in historial_equipos.items():
        anotados = datos["anotados"]
        recibidos = datos["recibidos"]
        totales = datos["totales"]
        base_fallback = float(fuerzas_base.get(eq, 113.0))
        temp = stats_temporada.get(eq)

        if len(anotados) >= 4:
            off_rec = extrapolacion_richardson(float(np.mean(anotados[:8])), float(np.mean(anotados[:4])))
            def_rec = extrapolacion_richardson(float(np.mean(recibidos[:8])), float(np.mean(recibidos[:4])))
            todos_los_puntajes.extend(anotados[:8])
        elif len(anotados) > 0:
            off_rec = float(np.mean(anotados))
            def_rec = float(np.mean(recibidos))
            todos_los_puntajes.extend(anotados)
        else:
            off_rec = temp["off"] if temp else base_fallback
            def_rec = temp["def"] if temp else 113.0

        # Mezcla 60% forma reciente + 40% temporada completa
        if temp:
            off_final = round(0.60 * off_rec + 0.40 * temp["off"], 2)
            def_final = round(0.60 * def_rec + 0.40 * temp["def"], 2)
        else:
            off_final = round(off_rec, 2)
            def_final = round(def_rec, 2)

        adaptabilidad_ritmo = float(np.std(totales[:8])) if len(totales) >= 3 else 10.0

        ventanas[eq] = {
            "off_R": off_final,
            "def_R": def_final,
            "ritmo_total_8": float(np.mean(totales[:8])) if totales else 226.0,
            "adaptabilidad": adaptabilidad_ritmo,
        }

    media_liga = float(np.mean(todos_los_puntajes)) if len(todos_los_puntajes) >= 20 else 113.5
    logging.info(f"📊 Media ofensiva real de la liga calibrada en: {media_liga:.1f} pts/equipo")
    return ventanas, media_liga


def proyectar_gauss_legendre(off_loc, def_loc, off_vis, def_vis, media_liga=113.5, adapt_loc=10.0, adapt_vis=10.0):
    off_l = 0.80 * off_loc + 0.20 * media_liga
    def_l = 0.80 * def_loc + 0.20 * media_liga
    off_v = 0.80 * off_vis + 0.20 * media_liga
    def_v = 0.80 * def_vis + 0.20 * media_liga

    proy_loc = (off_l + def_v) / 2.0
    proy_vis = (off_v + def_l) / 2.0

    empuje = ((off_l - media_liga) + (off_v - media_liga) + (def_l - media_liga) + (def_v - media_liga)) / 4.0
    if empuje > 2.0:
        estilo_dominante = "Ofensivo"
    elif empuje < -2.0:
        estilo_dominante = "Defensivo"
    else:
        estilo_dominante = "Equilibrado"

    return float(proy_loc), float(proy_vis), estilo_dominante


def sincronizar_titulares_y_puntajes():
    logging.info("🔄 Sincronizando plantillas y puntajes desde ESPN...")
    tz_mexico = timezone(timedelta(hours=-6))
    hoy = datetime.now(tz_mexico).date()
    meses_abreviados = {
        1: "ene", 2: "feb", 3: "mar", 4: "abr", 5: "may", 6: "jun",
        7: "jul", 8: "ago", 9: "sep", 10: "oct", 11: "nov", 12: "dic"
    }

    df_existente = pd.DataFrame()
    if os.path.exists(ARCHIVO_TITULARES):
        try:
            df_existente = pd.read_csv(ARCHIVO_TITULARES, encoding="utf-8-sig")
        except Exception:
            pass

    fechas_a_procesar = []
    current = hoy - timedelta(days=20)
    while current <= (hoy - timedelta(days=1)):
        col_nombre = f"{current.day} {meses_abreviados[current.month]}"
        fechas_a_procesar.append((current, col_nombre))
        current += timedelta(days=1)

    base_datos_jugadores = {}
    if not df_existente.empty and "Equipo" in df_existente.columns:
        for _, row in df_existente.iterrows():
            clave = (row.get("Equipo"), row.get("Posicion"), row.get("Jugador"))
            base_datos_jugadores[clave] = row.to_dict()

    for fecha_dt, col_nombre in fechas_a_procesar:
        fecha_str_api = fecha_dt.strftime("%Y%m%d")
        url_scoreboard = f"{ESPN_BASE}/scoreboard?dates={fecha_str_api}"
        try:
            resp = pedido_espn(url_scoreboard, timeout=10, max_retries=3)
            if resp is None or resp.status_code != 200:
                continue
            events = resp.json().get("events", [])
            if not events:
                continue

            for event in events:
                competitions = event.get("competitions", [])
                if not competitions:
                    continue
                if not competitions[0].get("status", {}).get("type", {}).get("completed", False):
                    continue

                event_id = event.get("id")
                url_summary = f"{ESPN_BASE}/summary?event={event_id}"
                sum_resp = pedido_espn(url_summary, timeout=5, max_retries=3)
                if sum_resp is None or sum_resp.status_code != 200:
                    continue

                boxscore = sum_resp.json().get("boxscore", {})
                for team_block in boxscore.get("players", []):
                    nombre_equipo = resolver_nombre_equipo(team_block.get("team", {}).get("displayName", "Equipo NBA"))
                    statistics_list = team_block.get("statistics", [])
                    if not statistics_list:
                        continue

                    labels = statistics_list[0].get("labels", [])
                    pts_index = 0
                    for idx, lbl in enumerate(labels):
                        if lbl.upper() in ["PTS", "POINTS"]:
                            pts_index = idx
                            break

                    for athlete_info in statistics_list[0].get("athletes", []):
                        athlete = athlete_info.get("athlete", {})
                        nombre_jugador = athlete.get("displayName", "")
                        posicion = athlete.get("position", {}).get("abbreviation", "BENCH")
                        stats_arr = athlete_info.get("stats", [])

                        if stats_arr and len(stats_arr) > pts_index:
                            try:
                                valor = str(stats_arr[pts_index]).strip()
                                if "-" in valor or valor == "":
                                    continue
                                pts = int(valor)
                                if 0 <= pts <= 75:
                                    clave = (nombre_equipo, posicion, nombre_jugador)
                                    if clave not in base_datos_jugadores:
                                        base_datos_jugadores[clave] = {
                                            "Equipo": nombre_equipo,
                                            "Posicion": posicion,
                                            "Jugador": nombre_jugador,
                                        }
                                    base_datos_jugadores[clave][col_nombre] = f"{pts} pts"
                            except ValueError:
                                pass
        except Exception as e:
            logging.error(f"Error sincronizando titulares: {e}")

    filas_finales = list(base_datos_jugadores.values())
    if filas_finales:
        df_nuevo = pd.DataFrame(filas_finales)
        orden_posiciones = {"PG": 1, "SG": 2, "SF": 3, "PF": 4, "C": 5, "BENCH": 6}
        if "Posicion" in df_nuevo.columns:
            df_nuevo["Pos_Rank"] = df_nuevo["Posicion"].map(orden_posiciones).fillna(99)
            df_nuevo = df_nuevo.sort_values(by=["Equipo", "Pos_Rank"]).drop(columns=["Pos_Rank"])
        df_nuevo.to_csv(ARCHIVO_TITULARES, index=False, encoding="utf-8-sig")


def actualizar_resultados_historicos_desde_espn():
    if not os.path.exists(ARCHIVO_HISTORIAL):
        return
    try:
        df_hist = pd.read_csv(ARCHIVO_HISTORIAL)
        if df_hist.empty:
            return

        if "Puntaje_Local_Real" not in df_hist.columns:
            df_hist["Puntaje_Local_Real"] = np.nan
            df_hist["Puntaje_Visita_Real"] = np.nan
            df_hist["Evaluado"] = False

        for idx, row in df_hist.iterrows():
            if bool(row.get("Evaluado", False)) and pd.notna(row.get("Puntaje_Local_Real")):
                continue

            fecha_str = str(row.get("Fecha", ""))
            local = row.get("Local", "")
            visitante = row.get("Visitante", "")
            if not fecha_str or not local:
                continue

            fecha_api = fecha_str.replace("-", "")
            url = f"{ESPN_BASE}/scoreboard?dates={fecha_api}"
            resp = pedido_espn(url, timeout=5, max_retries=3)
            if resp is None or resp.status_code != 200:
                continue

            for event in resp.json().get("events", []):
                comps = event.get("competitions", [])
                if not comps:
                    continue
                if not comps[0].get("status", {}).get("type", {}).get("completed", False):
                    continue

                loc_name, vis_name, pts_l, pts_v = "", "", 0, 0
                for comp in comps[0].get("competitors", []):
                    nombre = comp.get("team", {}).get("name", "")
                    score = int(comp.get("score", 0))
                    if comp.get("homeAway") == "home":
                        loc_name, pts_l = nombre, score
                    else:
                        vis_name, pts_v = nombre, score

                if normalizar_texto(local) in normalizar_texto(loc_name) and normalizar_texto(visitante) in normalizar_texto(vis_name):
                    df_hist.at[idx, "Puntaje_Local_Real"] = pts_l
                    df_hist.at[idx, "Puntaje_Visita_Real"] = pts_v
                    df_hist.at[idx, "Evaluado"] = True
                    break

        df_hist.to_csv(ARCHIVO_HISTORIAL, index=False)
    except Exception as e:
        logging.error(f"Error actualizando resultados históricos: {e}")


def detectar_lesiones_y_calcular_impacto(event_id, nombre_equipo, df_titulares=None):
    penizacion_total = 0.0
    alertas_equipo = []
    jugadores_fuera = set()
    jugadores_vistos = set()

    url_summary = f"{ESPN_BASE}/summary?event={event_id}"
    try:
        resp = pedido_espn(url_summary, timeout=8, max_retries=3)
        if resp is None or resp.status_code != 200:
            return penizacion_total, alertas_equipo, jugadores_fuera

        data = resp.json()
        injuries = data.get("injuries", [])
        if df_titulares is None:
            df_titulares = pd.read_csv(ARCHIVO_TITULARES, encoding="utf-8-sig") if os.path.exists(ARCHIVO_TITULARES) else pd.DataFrame()

        cols_fechas = [c for c in df_titulares.columns if c not in ("Equipo", "Posicion", "Jugador")] if not df_titulares.empty else []
        ultimas_cols = cols_fechas[-6:]

        for team_inj in injuries:
            team_name = resolver_nombre_equipo(team_inj.get("team", {}).get("displayName", ""))
            if normalizar_texto(nombre_equipo) in normalizar_texto(team_name) or normalizar_texto(team_name) in normalizar_texto(nombre_equipo):
                for inj in team_inj.get("injuries", []):
                    status = inj.get("status", "").upper()
                    es_out = "OUT" in status or "DOUBTFUL" in status
                    multiplicador = 0.22 if "OUT" in status else (
                        0.05 if "QUESTIONABLE" in status or "DAY-TO-DAY" in status or "DOUBTFUL" in status else 0.0
                    )
                    if multiplicador == 0.0:
                        continue

                    jugador = inj.get("athlete", {}).get("displayName", "")
                    if jugador in jugadores_vistos:
                        continue
                    jugadores_vistos.add(jugador)
                    if es_out:
                        jugadores_fuera.add(normalizar_texto(jugador))

                    details = inj.get("details", {})
                    motivo_raw = details.get("detail", details.get("type", "No especificado"))
                    motivo_texto = traducir_motivo_lesion(motivo_raw)
                    fecha_retorno = details.get("returnDate", "Por definir")

                    if not df_titulares.empty:
                        candidatos = df_titulares[
                            df_titulares["Jugador"].apply(
                                lambda x: isinstance(x, str) and (
                                    normalizar_texto(x) in normalizar_texto(jugador) or normalizar_texto(jugador) in normalizar_texto(x)
                                )
                            )
                        ]
                        if not candidatos.empty:
                            fila_jug = candidatos.iloc[0]
                            puntos_lista = []
                            jugo_reciente = False
                            for col in cols_fechas:
                                valor = str(fila_jug.get(col, ""))
                                if "pts" in valor.lower():
                                    try:
                                        pts_v = float(valor.lower().replace("pts", "").strip())
                                        puntos_lista.append(pts_v)
                                        if col in ultimas_cols:
                                            jugo_reciente = True
                                    except ValueError:
                                        continue

                            if puntos_lista:
                                prom = float(np.mean(puntos_lista))
                                factor_rol = 1.15 if ("PG" in str(fila_jug.get("Posicion", "")).upper() or "SG" in str(fila_jug.get("Posicion", "")).upper()) else 1.0
                                impacto_neto = (prom * multiplicador * factor_rol) if jugo_reciente else 0.0
                                penizacion_total += impacto_neto
                                alertas_equipo.append({
                                    "jugador": jugador,
                                    "equipo": nombre_equipo,
                                    "estatus": status,
                                    "motivo": motivo_texto,
                                    "fecha_regreso": fecha_retorno,
                                    "impacto_simulador": f"-{round(impacto_neto, 1)} pts" if impacto_neto > 0 else "Ya descontada en promedio",
                                })

        penizacion_total = min(penizacion_total, 8.5)

    except Exception as e:
        logging.error(f"Error consultando lesiones en ESPN para {nombre_equipo}: {e}")
    return penizacion_total, alertas_equipo, jugadores_fuera


def aprender_de_errores_historicos():
    memoria = {
        "sesgo_equipos": {},
        "ventaja_local": 2.3,
        "std_margen": 12.0,
        "std_total": 14.0,
        "ev_minimo": 0.04,
    }
    if not os.path.exists(ARCHIVO_HISTORIAL):
        return memoria

    try:
        df = pd.read_csv(ARCHIVO_HISTORIAL)
        if df.empty or "Puntaje_Local_Real" not in df.columns:
            return memoria

        eval_df = df[df["Puntaje_Local_Real"].notna() & df["Puntaje_Visita_Real"].notna()].copy()
        if len(eval_df) < 5:
            return memoria

        eval_df = eval_df.tail(60)
        errores_total, errores_margen = [], []
        errores_por_equipo = {}

        for _, row in eval_df.iterrows():
            loc = resolver_nombre_equipo(str(row.get("Local", "")))
            vis = resolver_nombre_equipo(str(row.get("Visitante", "")))
            real_l = float(row["Puntaje_Local_Real"])
            real_v = float(row["Puntaje_Visita_Real"])
            real_total = real_l + real_v
            real_margen = real_l - real_v

            sim_total = float(row.get("Promedio_Simulado", real_total))
            errores_total.append(real_total - sim_total)

            if "Proy_Local" in row and pd.notna(row["Proy_Local"]) and pd.notna(row.get("Proy_Visita")):
                proy_l = float(row["Proy_Local"])
                proy_v = float(row["Proy_Visita"])
                errores_margen.append(real_margen - (proy_l - proy_v))
                errores_por_equipo.setdefault(loc, []).append(real_l - proy_l)
                errores_por_equipo.setdefault(vis, []).append(real_v - proy_v)

        if len(errores_total) >= 8:
            memoria["std_total"] = float(np.clip(np.std(errores_total), 12.0, 18.0))

        if len(errores_margen) >= 8:
            memoria["ventaja_local"] = float(np.clip(np.mean(errores_margen), 1.0, 4.0))
            memoria["std_margen"] = float(np.clip(np.std(errores_margen), 11.0, 16.0))

        for eq, errs in errores_por_equipo.items():
            ultimos = errs[-6:]
            if len(ultimos) >= 2:
                memoria["sesgo_equipos"][eq] = float(np.clip(np.mean(ultimos) * 0.25, -4.0, 4.0))

        logging.info(
            f"🧠 Aprendizaje NBA aplicado ({len(eval_df)} juegos): Localía={memoria['ventaja_local']:+.2f} pts | "
            f"StdMargen={memoria['std_margen']:.1f} | StdTotal={memoria['std_total']:.1f}"
        )
    except Exception as e:
        logging.warning(f"Error en módulo de aprendizaje: {e}")

    return memoria


def funcion_costo_historico(pesos, df_hist):
    error_total = 0.0
    validos = 0
    for _, row in df_hist.iterrows():
        try:
            prom_sim = float(row.get("Promedio_Simulado", 225.5))
            pred_total = prom_sim * pesos[0] * pesos[2]
            if pd.notna(row.get("Puntaje_Local_Real")) and pd.notna(row.get("Puntaje_Visita_Real")):
                total_objetivo = float(row.get("Puntaje_Local_Real", 0.0)) + float(row.get("Puntaje_Visita_Real", 0.0))
            else:
                continue
            error_total += (pred_total - total_objetivo) ** 2
            validos += 1
        except Exception:
            continue
    return error_total / max(validos, 1)


def optimizar_pesos_modelo():
    if not os.path.exists(ARCHIVO_HISTORIAL):
        return [1.0, 1.0, 1.0]
    try:
        df_hist = pd.read_csv(ARCHIVO_HISTORIAL)
        eval_df = df_hist[df_hist["Puntaje_Local_Real"].notna()].tail(40) if "Puntaje_Local_Real" in df_hist.columns else pd.DataFrame()
        if len(eval_df) < 10:
            return [1.0, 1.0, 1.0]
        resultado = minimize(
            funcion_costo_historico,
            [1.0, 1.0, 1.0],
            args=(eval_df,),
            method="SLSQP",
            bounds=[(0.96, 1.04), (0.96, 1.04), (0.97, 1.03)],
        )
        if resultado.success:
            return resultado.x
    except Exception:
        pass
    return [1.0, 1.0, 1.0]


def obtener_equipos_jugaron_fecha(fecha_dt):
    jugaron = set()
    url = f"{ESPN_BASE}/scoreboard?dates={fecha_dt.strftime('%Y%m%d')}"
    resp = pedido_espn(url, timeout=8, max_retries=2)
    if resp and resp.status_code == 200:
        for ev in resp.json().get("events", []):
            for comp in ev.get("competitions", [{}])[0].get("competitors", []):
                eq = resolver_nombre_equipo(comp.get("team", {}).get("name", ""))
                if eq:
                    jugaron.add(eq)
    return jugaron


def obtener_cartelera_y_boxscore_avanzado(memoria_aprendizaje, df_titulares=None, dias_adelante=2):
    partidos = []
    tz_mexico = timezone(timedelta(hours=-6))
    hoy_dt = datetime.now(tz_mexico).date()

    ventanas_richardson, media_liga = obtener_ventanas_richardson_espn(TIERS_BASE_EQUIPOS, dias_atras=22)
    sesgos_eq = memoria_aprendizaje.get("sesgo_equipos", {})

    mapa_odds = obtener_lineas_principales("basketball_nba")

    todas_las_alertas = []
    for offset in range(dias_adelante):
        fecha_obj = hoy_dt + timedelta(days=offset)
        fecha_str_iso = fecha_obj.strftime("%Y-%m-%d")
        fecha_api = fecha_obj.strftime("%Y%m%d")

        equipos_b2b = obtener_equipos_jugaron_fecha(fecha_obj - timedelta(days=1))
        url = f"{ESPN_BASE}/scoreboard?dates={fecha_api}"

        try:
            response = pedido_espn(url, timeout=10, max_retries=3)
            if response is None or response.status_code != 200:
                continue

            for event in response.json().get("events", []):
                event_id = event.get("id")
                competitions = event.get("competitions", [])
                if not competitions:
                    continue
                comp_data = competitions[0]
                local_team, visitante_team = None, None
                for comp in comp_data.get("competitors", []):
                    nombre_equipo = resolver_nombre_equipo(comp.get("team", {}).get("name", ""))
                    if comp.get("homeAway") == "home":
                        local_team = nombre_equipo
                    else:
                        visitante_team = nombre_equipo

                if not local_team or not visitante_team:
                    continue

                r_loc = ventanas_richardson.get(local_team, {"off_R": TIERS_BASE_EQUIPOS.get(local_team, 113.0), "def_R": 113.0, "adaptabilidad": 10.0})
                r_vis = ventanas_richardson.get(visitante_team, {"off_R": TIERS_BASE_EQUIPOS.get(visitante_team, 113.0), "def_R": 113.0, "adaptabilidad": 10.0})

                pen_loc, alert_loc, fuera_loc = detectar_lesiones_y_calcular_impacto(event_id, local_team, df_titulares=df_titulares)
                pen_vis, alert_vis, fuera_vis = detectar_lesiones_y_calcular_impacto(event_id, visitante_team, df_titulares=df_titulares)
                todas_las_alertas.extend(alert_loc + alert_vis)

                fatiga_loc = 1.0 if local_team in equipos_b2b else 0.0
                fatiga_vis = 1.5 if visitante_team in equipos_b2b else 0.0
                ajuste_aprendido_loc = sesgos_eq.get(local_team, 0.0)
                ajuste_aprendido_vis = sesgos_eq.get(visitante_team, 0.0)

                off_loc_ajustada = max(95.0, r_loc["off_R"] - pen_loc - fatiga_loc + ajuste_aprendido_loc)
                off_vis_ajustada = max(95.0, r_vis["off_R"] - pen_vis - fatiga_vis + ajuste_aprendido_vis)

                stats_loc = {
                    "PTS_OFENSIVA": off_loc_ajustada,
                    "DEF_PROPIA": r_loc["def_R"],
                    "DEF_R_RIVAL": r_vis["def_R"],
                    "MEDIA_LIGA": media_liga,
                    "ADAPTABILIDAD": r_loc.get("adaptabilidad", 10.0),
                    "RITMO": 1.0,
                    "FACTOR_FORMA": 1.0,
                }
                stats_vis = {
                    "PTS_OFENSIVA": off_vis_ajustada,
                    "DEF_PROPIA": r_vis["def_R"],
                    "DEF_R_RIVAL": r_loc["def_R"],
                    "MEDIA_LIGA": media_liga,
                    "ADAPTABILIDAD": r_vis.get("adaptabilidad", 10.0),
                    "RITMO": 1.0,
                    "FACTOR_FORMA": 1.0,
                }

                linea_apuesta = None
                spread_local = 0.0
                tiene_spread_real = False
                momio_ml_local = None
                momio_ml_visita = None
                momio_spread_local = 1.90
                momio_spread_visita = 1.90
                over_odds, under_odds = 1.90, 1.90
                tiene_odds_reales = False
                odds_event_id = ""
                bookmaker = "ESPN"

                odds_casa = buscar_linea_partido(mapa_odds, local_team, visitante_team)
                if odds_casa:
                    odds_event_id = odds_casa.get("odds_event_id", "")
                    bookmaker = odds_casa.get("bookmaker", "Casa")
                    if odds_casa.get("total_line"):
                        linea_apuesta = float(odds_casa["total_line"])
                        tiene_odds_reales = True
                    if odds_casa.get("spread_home") is not None:
                        spread_local = float(odds_casa["spread_home"])
                        tiene_spread_real = True
                    if odds_casa.get("ml_home"):
                        momio_ml_local = float(odds_casa["ml_home"])
                    if odds_casa.get("ml_away"):
                        momio_ml_visita = float(odds_casa["ml_away"])
                    momio_spread_local = float(odds_casa.get("spread_home_odds", 1.90))
                    momio_spread_visita = float(odds_casa.get("spread_away_odds", 1.90))
                    over_odds = float(odds_casa.get("over_odds", 1.90))
                    under_odds = float(odds_casa.get("under_odds", 1.90))
                else:
                    odds_info = comp_data.get("odds", [])
                    if odds_info:
                        o0 = odds_info[0]
                        if o0.get("overUnder") is not None:
                            try:
                                val_ou = float(o0.get("overUnder"))
                                if 200.0 <= val_ou <= 265.0:
                                    linea_apuesta = val_ou
                                    tiene_odds_reales = True
                            except Exception:
                                pass

                        if o0.get("spread") is not None:
                            try:
                                val_sp = float(o0.get("spread"))
                                if val_sp != 0.0:
                                    spread_local = val_sp
                                    tiene_spread_real = True
                                    home_fav = o0.get("homeTeamOdds", {}).get("favorite")
                                    away_fav = o0.get("awayTeamOdds", {}).get("favorite")
                                    if home_fav is True and spread_local > 0:
                                        spread_local = -spread_local
                                    elif away_fav is True and spread_local < 0:
                                        spread_local = abs(spread_local)
                            except Exception:
                                pass

                        home_odds = o0.get("homeTeamOdds", {})
                        away_odds = o0.get("awayTeamOdds", {})
                        if home_odds.get("moneyLine") is not None:
                            momio_ml_local = americano_a_decimal(home_odds.get("moneyLine"), 1.85)
                        elif tiene_spread_real:
                            momio_ml_local = estimar_momios_desde_spread(spread_local)

                        if away_odds.get("moneyLine") is not None:
                            momio_ml_visita = americano_a_decimal(away_odds.get("moneyLine"), 1.95)
                        elif tiene_spread_real:
                            momio_ml_visita = estimar_momios_desde_spread(-spread_local)

                        momio_spread_local = americano_a_decimal(home_odds.get("spreadOdds", home_odds.get("price", -110)), 1.90)
                        momio_spread_visita = americano_a_decimal(away_odds.get("spreadOdds", away_odds.get("price", -110)), 1.90)

                if linea_apuesta is None:
                    linea_apuesta = round(max(210.0, min(245.0, (off_loc_ajustada + off_vis_ajustada + r_loc["def_R"] + r_vis["def_R"]) / 2.0)), 1)

                partidos.append({
                    "fecha": fecha_str_iso,
                    "event_id": event_id,
                    "odds_event_id": odds_event_id,
                    "bookmaker": bookmaker,
                    "local": local_team,
                    "visitante": visitante_team,
                    "stats_loc": stats_loc,
                    "stats_vis": stats_vis,
                    "linea": linea_apuesta,
                    "tiene_odds_reales": tiene_odds_reales,
                    "tiene_spread_real": tiene_spread_real,
                    "spread_local": spread_local,
                    "momio_ml_local": momio_ml_local,
                    "momio_ml_visita": momio_ml_visita,
                    "momio_spread_local": momio_spread_local,
                    "momio_spread_visita": momio_spread_visita,
                    "over_odds": over_odds,
                    "under_odds": under_odds,
                    "jugadores_fuera": fuera_loc | fuera_vis,
                    "equipos_b2b": equipos_b2b,
                })
        except Exception as e:
            logging.error(f"Error procesando cartelera ({fecha_str_iso}): {e}")

    contexto_nlp = analizar_contexto_nlp_jornada(partidos, todas_las_alertas)
    for p in partidos:
        llave = f"{p['local']} vs {p['visitante']}"
        info_nlp = contexto_nlp.get(llave, {})
        adj_l = float(np.clip(float(info_nlp.get("ajuste_local", 0.0)), -2.0, 2.0))
        adj_v = float(np.clip(float(info_nlp.get("ajuste_visita", 0.0)), -2.0, 2.0))
        p["stats_loc"]["PTS_OFENSIVA"] = max(92.0, p["stats_loc"]["PTS_OFENSIVA"] + adj_l)
        p["stats_vis"]["PTS_OFENSIVA"] = max(92.0, p["stats_vis"]["PTS_OFENSIVA"] + adj_v)
        p["nlp_resumen"] = info_nlp.get("resumen_tactico", "")

    ahora = datetime.now(tz_mexico)
    datos_json = {
        "fecha": ahora.strftime("%Y-%m-%d"),
        "ultima_actualizacion": ahora.strftime("%H:%M UTC-6"),
        "mensaje_general": "🏥 Reporte médico y contexto NLP procesados (Hoy + Mañana).",
        "alertas_criticas": todas_las_alertas,
        "contexto_nlp": contexto_nlp,
    }
    with open(ARCHIVO_LESIONES, "w", encoding="utf-8") as f:
        json.dump(datos_json, f, ensure_ascii=False, indent=4)

    return partidos


def evaluar_oportunidades_financieras(
    local,
    visitante,
    margen_proyectado,
    promedio_simulado,
    linea_apuesta,
    tiene_odds_reales,
    spread_local,
    momio_ml_local,
    momio_ml_visita,
    momio_spread_local,
    momio_spread_visita,
    memoria_aprendizaje,
    estilo_dominante="Equilibrado",
    tiene_spread_real=False,
    over_odds=1.90,
    under_odds=1.90,
    props_patron=None,
):
    std_margen = memoria_aprendizaje.get("std_margen", 12.0)
    std_total = memoria_aprendizaje.get("std_total", 14.0)
    ev_minimo = memoria_aprendizaje.get("ev_minimo", 0.04)
    ev_max_sano = 0.20

    if not tiene_spread_real or spread_local == 0.0:
        spread_local = -round(margen_proyectado * 2.0) / 2.0
        if spread_local == 0.0:
            spread_local = -1.5 if margen_proyectado >= 0 else 1.5

    if momio_ml_local is None:
        momio_ml_local = estimar_momios_desde_spread(spread_local)
    if momio_ml_visita is None:
        momio_ml_visita = estimar_momios_desde_spread(-spread_local)

    if spread_local < 0:
        fav_casa, dog_casa = local, visitante
        spread_fav = spread_local
        spread_dog = abs(spread_local)
        momio_fav_spread = momio_spread_local
        momio_dog_spread = momio_spread_visita
        momio_fav_ml = momio_ml_local
        momio_dog_ml = momio_ml_visita
    else:
        fav_casa, dog_casa = visitante, local
        spread_fav = -spread_local
        spread_dog = abs(spread_fav)
        momio_fav_spread = momio_spread_visita
        momio_dog_spread = momio_spread_local
        momio_fav_ml = momio_ml_visita
        momio_dog_ml = momio_ml_local

    candidatos_lado = []
    trampa_vegas = False
    margen_fav_casa = margen_proyectado if fav_casa == local else -margen_proyectado
    prob_ml_fav = float(norm.cdf(margen_fav_casa / std_margen))
    ev_ml_fav = (prob_ml_fav * momio_fav_ml) - 1.0

    diferencia_masiva = abs(margen_fav_casa - abs(spread_fav))
    if tiene_spread_real and diferencia_masiva >= 6.5:
        trampa_vegas = True

    if tiene_spread_real and not trampa_vegas:
        if 1.48 <= momio_fav_ml <= 2.10 and prob_ml_fav >= 0.62 and ev_minimo <= ev_ml_fav <= ev_max_sano:
            candidatos_lado.append({
                "tipo": "Moneyline Seguro",
                "texto": f"{fav_casa} a Ganar (ML) @ {momio_fav_ml:.2f}",
                "detalle": f"Cuota rentable sin arriesgar hándicap · Prob. {prob_ml_fav*100:.1f}% · EV +{ev_ml_fav*100:.1f}%",
                "prob": prob_ml_fav,
                "ev": ev_ml_fav,
                "momio": momio_fav_ml,
                "score": (prob_ml_fav * 100) + (ev_ml_fav * 80) + 10.0,
            })

        if margen_fav_casa >= 6.5:
            linea_segura_ideal = -max(3.5, round((margen_fav_casa - 4.0) * 2.0) / 2.0)
            for linea_eval in sorted({spread_fav, linea_segura_ideal, -4.5, -5.5}):
                if linea_eval >= -2.5 or abs(linea_eval) > (margen_fav_casa - 3.0):
                    continue
                puntos_comprados = max(0.0, linea_eval - spread_fav)
                momio_eval = estimar_momio_ajustado(momio_fav_spread, puntos_comprados)
                if not (1.40 <= momio_eval <= 2.05):
                    continue
                prob_cov = float(norm.cdf((margen_fav_casa + linea_eval) / std_margen))
                ev_cov = (prob_cov * momio_eval) - 1.0
                if prob_cov >= 0.60 and ev_minimo <= ev_cov <= ev_max_sano:
                    etiqueta = "Hándicap Alternativo Seguro (-)" if puntos_comprados > 0.5 else "Hándicap Favorito (-)"
                    candidatos_lado.append({
                        "tipo": etiqueta,
                        "texto": f"{fav_casa} Hándicap ({linea_eval:+.1f}) @ ~{momio_eval:.2f}",
                        "detalle": f"Prob. cubrir {prob_cov*100:.1f}% · EV +{ev_cov*100:.1f}% (Proy: {fav_casa} +{margen_fav_casa:.1f})",
                        "prob": prob_cov,
                        "ev": ev_cov,
                        "momio": momio_eval,
                        "score": (prob_cov * 100) + (ev_cov * 80) + 6.0,
                    })

        margen_dog_casa = -margen_fav_casa
        for extra in [0.0, 3.0]:
            linea_dog_eval = spread_dog + extra
            momio_eval = estimar_momio_ajustado(momio_dog_spread, extra)
            if not (1.45 <= momio_eval <= 2.00):
                continue
            prob_cov = float(norm.cdf((margen_dog_casa + linea_dog_eval) / std_margen))
            ev_cov = (prob_cov * momio_eval) - 1.0
            if prob_cov >= 0.62 and ev_minimo <= ev_cov <= ev_max_sano:
                etiqueta = "Underdog Valor Casa (+)" if extra == 0 else "Underdog Protegido (+)"
                candidatos_lado.append({
                    "tipo": etiqueta,
                    "texto": f"{dog_casa} Hándicap (+{linea_dog_eval:.1f}) @ {momio_eval:.2f}",
                    "detalle": f"Prob. cubrir {prob_cov*100:.1f}% · EV +{ev_cov*100:.1f}% (Casa fav: {fav_casa} {spread_fav:+.1f})",
                    "prob": prob_cov,
                    "ev": ev_cov,
                    "momio": momio_eval,
                    "score": (prob_cov * 100) + (ev_cov * 80) + 4.0,
                })

    candidatos_lado.sort(key=lambda x: x["score"], reverse=True)

    mejor_total = None
    diferencia_ou = promedio_simulado - linea_apuesta
    if tiene_odds_reales and abs(spread_local) < 11.5:
        es_over = diferencia_ou > 0
        cumple_filtro_ou = (
            (es_over and 4.5 <= diferencia_ou <= 13.0) or
            (not es_over and -13.0 <= diferencia_ou <= -6.0 and estilo_dominante == "Defensivo")
        )
        if cumple_filtro_ou:
            tipo_ou = "Altas (Over)" if es_over else "Bajas (Under)"
            linea_ou_segura = round(linea_apuesta - 2.5, 1) if es_over else round(linea_apuesta + 2.5, 1)
            momio_base_ou = over_odds if es_over else under_odds
            momio_ou_est = estimar_momio_ajustado(momio_base_ou, 2.5)
            prob_ou = (
                float(norm.cdf((promedio_simulado - linea_ou_segura) / std_total))
                if es_over else
                float(norm.cdf((linea_ou_segura - promedio_simulado) / std_total))
            )
            ev_ou = (prob_ou * momio_ou_est) - 1.0
            prob_min_req = 0.62 if es_over else 0.66

            if 1.45 <= momio_ou_est <= 2.00 and prob_ou >= prob_min_req and ev_minimo <= ev_ou <= ev_max_sano:
                mejor_total = {
                    "tipo": f"Totales {tipo_ou}",
                    "texto": f"{tipo_ou} ({linea_ou_segura}) @ ~{momio_ou_est:.2f}",
                    "detalle": f"Proyección: {promedio_simulado:.1f} vs Casa: {linea_apuesta} · Prob. {prob_ou*100:.1f}% · EV +{ev_ou*100:.1f}% · Ritmo {estilo_dominante}",
                    "prob": prob_ou,
                    "ev": ev_ou,
                    "momio": momio_ou_est,
                    "score": (prob_ou * 100) + (ev_ou * 80) + 3.0,
                }

    mejor_prop = props_patron[0] if props_patron else None

    return candidatos_lado, mejor_total, mejor_prop, fav_casa, spread_fav, trampa_vegas


def generar_recomendacion_corta(
    local,
    visitante,
    pred_ganador,
    prob_ganador_pct,
    margen_proyectado,
    promedio_simulado,
    linea_apuesta,
    tiene_odds_reales,
    spread_local,
    momio_ml_local,
    momio_ml_visita,
    momio_spread_local,
    momio_spread_visita,
    memoria_aprendizaje,
    estilo_dominante="Equilibrado",
    nlp_resumen="",
    tiene_spread_real=False,
    over_odds=1.90,
    under_odds=1.90,
    props_patron=None,
    bookmaker="ESPN",
):
    candidatos_lado, mejor_total, mejor_prop, fav_casa, spread_fav, trampa_vegas = evaluar_oportunidades_financieras(
        local, visitante, margen_proyectado, promedio_simulado, linea_apuesta,
        tiene_odds_reales, spread_local, momio_ml_local, momio_ml_visita,
        momio_spread_local, momio_spread_visita, memoria_aprendizaje,
        estilo_dominante=estilo_dominante, tiene_spread_real=tiene_spread_real,
        over_odds=over_odds, under_odds=under_odds, props_patron=props_patron,
    )

    margen_abs = abs(margen_proyectado)
    etiqueta_linea = f"Línea {bookmaker}: <b>{fav_casa} ({spread_fav:+.1f})</b>" if tiene_spread_real else f"Línea est. modelo: <b>{fav_casa} ({spread_fav:+.1f})</b>"
    lineas = [
        f"• <b>Análisis:</b> Modelo proyecta <b>{pred_ganador}</b> (+{margen_abs:.1f} pts) · {etiqueta_linea}."
    ]

    pool_parley = []
    if candidatos_lado:
        top = candidatos_lado[0]
        pool_parley.append(top)
        lineas.append(f"🎯 <b>Apuesta Recomendada ({top['tipo']}):</b> <b>{top['texto']}</b> ({top['detalle']})")
    elif trampa_vegas:
        lineas.append(
            f"🛑 <b>Veredicto Lado (Filtro de Humildad):</b> Divergencia extrema contra Las Vegas ({fav_casa} {spread_fav:+.1f}). Posible trampa del mercado. <i>Evitar lado.</i>"
        )
    else:
        lineas.append("🛑 <b>Veredicto Lado:</b> Sin ventaja matemática sana contra la casa. <i>Evitar lado.</i>")

    if mejor_total:
        pool_parley.append(mejor_total)
        lineas.append(f"🎯 <b>Alternativa Totales (Alta Confianza):</b> <b>{mejor_total['texto']}</b> [{mejor_total['detalle']}]")

    if mejor_prop:
        pool_parley.append(mejor_prop)
        lineas.append(f"⭐ <b>Player Prop Patrón (Minutos / Peso Rival / Uso):</b> <b>{mejor_prop['texto']}</b> [{mejor_prop['detalle']}]")

    if nlp_resumen:
        lineas.append(f"📰 <b>Contexto NLP:</b> <i>{nlp_resumen}</i>")

    pool_parley.sort(key=lambda x: x["score"], reverse=True)
    mejor_pick_parley = pool_parley[0] if pool_parley else None

    return "<br>".join(lineas), mejor_pick_parley


def simular_monte_carlo_con_rotacion(partido, pesos_optimos, memoria_aprendizaje, df_jugadores_nba=None):
    local = partido["local"]
    visitante = partido["visitante"]
    stats_loc = partido["stats_loc"]
    stats_vis = partido["stats_vis"]
    linea_apuesta = partido["linea"]
    tiene_odds_reales = partido.get("tiene_odds_reales", False)
    tiene_spread_real = partido.get("tiene_spread_real", False)
    spread_local = partido.get("spread_local", 0.0)
    momio_ml_local = partido.get("momio_ml_local")
    momio_ml_visita = partido.get("momio_ml_visita")
    momio_spread_local = partido.get("momio_spread_local", 1.90)
    momio_spread_visita = partido.get("momio_spread_visita", 1.90)
    over_odds = partido.get("over_odds", 1.90)
    under_odds = partido.get("under_odds", 1.90)
    nlp_resumen = partido.get("nlp_resumen", "")
    bookmaker = partido.get("bookmaker", "ESPN")

    off_loc = stats_loc["PTS_OFENSIVA"] * stats_loc["FACTOR_FORMA"]
    off_vis = stats_vis["PTS_OFENSIVA"] * stats_vis["FACTOR_FORMA"]
    def_loc = stats_loc.get("DEF_PROPIA", stats_vis.get("DEF_R_RIVAL", 113.5))
    def_vis = stats_vis.get("DEF_PROPIA", stats_loc.get("DEF_R_RIVAL", 113.5))
    media_liga = stats_loc.get("MEDIA_LIGA", 113.5)
    adapt_loc = stats_loc.get("ADAPTABILIDAD", 10.0)
    adapt_vis = stats_vis.get("ADAPTABILIDAD", 10.0)

    proy_loc_gauss, proy_vis_gauss, estilo_dominante = proyectar_gauss_legendre(
        off_loc, def_loc, off_vis, def_vis,
        media_liga=media_liga, adapt_loc=adapt_loc, adapt_vis=adapt_vis,
    )

    proyeccion_loc_final = proy_loc_gauss * pesos_optimos[0] * pesos_optimos[2]
    proyeccion_vis_final = proy_vis_gauss * pesos_optimos[1] * pesos_optimos[2]

    ventaja_local = memoria_aprendizaje.get("ventaja_local", 2.3)
    std_margen = memoria_aprendizaje.get("std_margen", 12.0)

    n_sims = 2000
    np.random.seed(int(datetime.now().timestamp()) % 1000000)
    puntos_locales_sim = np.clip(np.random.normal(proyeccion_loc_final, 9.5, n_sims), 80, 155)
    puntos_visitas_sim = np.clip(np.random.normal(proyeccion_vis_final, 9.5, n_sims), 80, 155)
    total_puntos_sim = puntos_locales_sim + puntos_visitas_sim

    promedio_simulado = float(np.mean(total_puntos_sim))
    prob_over = float(np.sum(total_puntos_sim > linea_apuesta) / n_sims * 100)

    margen_proyectado = (proyeccion_loc_final + ventaja_local) - proyeccion_vis_final
    prob_local = float(norm.cdf(margen_proyectado / std_margen))
    prob_ganador_pct = max(prob_local, 1.0 - prob_local) * 100.0
    pred_ganador = local if prob_local >= 0.5 else visitante

    # Consultar Player Props NBA (Puntos, Rebotes, Asistencias y PRA) desde The Odds API
    props_patron = []
    if partido.get("odds_event_id") and df_jugadores_nba is not None and not df_jugadores_nba.empty:
        props_raw = obtener_player_props(
            "basketball_nba",
            partido["odds_event_id"],
            [
                "player_points",
                "player_rebounds",
                "player_assists",
                "player_points_rebounds_assists",
            ],
        )
        props_patron = evaluar_patrones_props_nba(
            props_raw,
            df_jugadores_nba,
            spread_abs=abs(spread_local),
            jugadores_fuera=partido.get("jugadores_fuera"),
            local=local,
            visitante=visitante,
            def_loc=def_loc,
            def_vis=def_vis,
            media_liga=media_liga,
            es_torneo=PLAYOFFS_MODE,
            equipos_b2b=partido.get("equipos_b2b"),
            total_vegas=linea_apuesta,
        )

    recomendacion_texto, mejor_pick_parley = generar_recomendacion_corta(
        local,
        visitante,
        pred_ganador,
        round(prob_ganador_pct, 1),
        round(margen_proyectado, 1),
        round(promedio_simulado, 1),
        linea_apuesta,
        tiene_odds_reales,
        spread_local,
        momio_ml_local,
        momio_ml_visita,
        momio_spread_local,
        momio_spread_visita,
        memoria_aprendizaje,
        estilo_dominante=estilo_dominante,
        nlp_resumen=nlp_resumen,
        tiene_spread_real=tiene_spread_real,
        over_odds=over_odds,
        under_odds=under_odds,
        props_patron=props_patron,
        bookmaker=bookmaker,
    )

    if mejor_pick_parley and mejor_pick_parley["prob"] >= 0.65:
        semaforo_ganador = "🟢 VERDE (Alta Confiabilidad)"
    elif mejor_pick_parley:
        semaforo_ganador = "🟡 AMARILLO (Valor Moderado)"
    else:
        semaforo_ganador = "🔴 ROJO (Sin Valor / Evitar)"

    distancia_linea = abs(promedio_simulado - linea_apuesta)
    if tiene_odds_reales and abs(spread_local) < 11.5 and 5.0 <= distancia_linea <= 13.0:
        semaforo_puntos = "🟢 GRAN VALOR (Divergencia Fuerte vs Vegas)"
    elif tiene_odds_reales and abs(spread_local) < 11.5 and distancia_linea >= 3.5:
        semaforo_puntos = "🟡 VALOR MODERADO (Margen Aceptable)"
    else:
        semaforo_puntos = "⚪ NEUTRO (Línea Cerrada / Sin Ventaja)"

    fecha_partido = partido.get("fecha") or datetime.now(timezone(timedelta(hours=-6))).strftime("%Y-%m-%d")
    return {
        "Fecha": fecha_partido,
        "Local": local,
        "Visitante": visitante,
        "Pred_Ganador": pred_ganador,
        "Prob_Ganador_Pct": round(prob_ganador_pct, 1),
        "Semaforo_Ganador": semaforo_ganador,
        "Line_Apuesta": linea_apuesta,
        "Pred_OU": "OVER" if prob_over > 50 else "DEBAJO",
        "Promedio_Simulado": round(promedio_simulado, 1),
        "Proy_Local": round(proyeccion_loc_final, 1),
        "Proy_Visita": round(proyeccion_vis_final, 1),
        "Semaforo_Puntos": semaforo_puntos,
        "Modo_Playoffs": PLAYOFFS_MODE,
        "Recomendacion_Autonoma": recomendacion_texto,
        "Parley_Pick": mejor_pick_parley["texto"] if mejor_pick_parley else "",
        "Parley_Prob": round(mejor_pick_parley["prob"] * 100, 1) if mejor_pick_parley else 0.0,
        "Parley_EV": round(mejor_pick_parley["ev"] * 100, 1) if mejor_pick_parley else 0.0,
        "Parley_Tipo": mejor_pick_parley["tipo"] if mejor_pick_parley else "",
        "Parley_Detalle": mejor_pick_parley["detalle"] if mejor_pick_parley else "",
    }


if __name__ == "__main__":
    logging.info("🤖 Iniciando ejecución autónoma NBA (Standings 60/40 + Minutos/PPM + PTS/REB/AST/PRA + Uso + B2B)...")
    sincronizar_titulares_y_puntajes()
    sincronizar_jugadores_nba(dias_atras=25)
    actualizar_resultados_historicos_desde_espn()
    memoria_aprendida = aprender_de_errores_historicos()
    pesos_calibrados = optimizar_pesos_modelo()

    df_titulares = pd.DataFrame()
    if os.path.exists(ARCHIVO_TITULARES):
        try:
            df_titulares = pd.read_csv(ARCHIVO_TITULARES, encoding="utf-8-sig")
        except Exception:
            pass

    df_jugadores_nba = pd.DataFrame()
    if os.path.exists(ARCHIVO_JUGADORES_NBA):
        try:
            df_jugadores_nba = pd.read_csv(ARCHIVO_JUGADORES_NBA, encoding="utf-8-sig")
        except Exception:
            pass

    partidos_cartelera = obtener_cartelera_y_boxscore_avanzado(
        memoria_aprendida, df_titulares=df_titulares, dias_adelante=2
    )

    if not partidos_cartelera:
        logging.warning("No hubo partidos en cartelera o la API no respondió; no se registran predicciones artificiales.")
    else:
        nuevos_registros = [
            simular_monte_carlo_con_rotacion(
                p, pesos_calibrados, memoria_aprendida, df_jugadores_nba=df_jugadores_nba
            )
            for p in partidos_cartelera
        ]
        df_new = pd.DataFrame(nuevos_registros)
        if os.path.exists(ARCHIVO_HISTORIAL):
            try:
                df_existing = pd.read_csv(ARCHIVO_HISTORIAL)
                if not df_existing.empty:
                    df_merged = pd.concat([df_existing, df_new], ignore_index=True)
                    df_merged = df_merged.drop_duplicates(subset=["Fecha", "Local", "Visitante"], keep="last")
                    df_merged.to_csv(ARCHIVO_HISTORIAL, index=False)
                else:
                    df_new.to_csv(ARCHIVO_HISTORIAL, index=False)
            except Exception:
                df_new.to_csv(ARCHIVO_HISTORIAL, index=False)
        else:
            df_new.to_csv(ARCHIVO_HISTORIAL, index=False)

    logging.info("✨ ¡Proceso NBA completado con éxito!")
