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

TIERS_BASE_EQUIPOS = {
    "Celtics": 118.0, "Thunder": 114.5, "Cavaliers": 113.5, "Nuggets": 113.0, "Mavericks": 115.5,
    "Spurs": 117.0, "Bucks": 103.0, "76ers": 116.5, "Timberwolves": 114.0, "Knicks": 114.0,
    "Suns": 109.5, "Rockets": 113.0, "Lakers": 116.5, "Warriors": 112.0, "Kings": 112.0,
    "Magic": 111.0, "Pacers": 109.0, "Grizzlies": 110.5, "Pistons": 112.0, "Heat": 109.5,
    "Clippers": 109.0, "Pelicans": 108.5, "Hawks": 108.0, "Bulls": 107.5, "Raptors": 106.0,
    "Jazz": 105.0, "Hornets": 104.5, "Blazers": 104.0, "Trail Blazers": 104.0, "Wizards": 103.5,
    "Nets": 103.0,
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
    return ''.join(c for c in unicodedata.normalize('NFD', texto) if unicodedata.category(c) != 'Mn').lower().strip()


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
        elif p < 0:
            return round(1.0 + (100.0 / abs(p)), 2)
    except Exception:
        pass
    return default


def estimar_momio_ajustado(momio_base, puntos_comprados):
    """Estima el momio decimal al comprar puntos a favor (bajar hándicap negativo o subir positivo)."""
    if puntos_comprados <= 0:
        return momio_base
    momio_est = momio_base - (puntos_comprados * 0.085)
    return round(max(1.08, momio_est), 2)


def estimar_momios_desde_spread(spread_equipo):
    """Estima momio ML realista a partir de un spread negativo o positivo."""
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
# MÉTODOS NUMÉRICOS: EXTRAPOLACIÓN DE RICHARDSON + GAUSS-LEGENDRE CON RITMO (PACE)
# ==============================================================================

def extrapolacion_richardson(q_h, q_h2, p=2, max_delta=4.0):
    r = ((2**p) * q_h2 - q_h) / ((2**p) - 1)
    return float(np.clip(r, q_h - max_delta, q_h + max_delta))


def obtener_ventanas_richardson_espn(fuerzas_base, dias_atras=22):
    logging.info("📐 Calculando ventanas de 8 y 4 partidos + Ritmo (Pace) desde ESPN...")
    tz_mexico = timezone(timedelta(hours=-6))
    hoy = datetime.now(tz_mexico).date()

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

        if len(anotados) >= 4:
            off_8 = float(np.mean(anotados[:8]))
            off_4 = float(np.mean(anotados[:4]))
            def_8 = float(np.mean(recibidos[:8]))
            def_4 = float(np.mean(recibidos[:4]))
            todos_los_puntajes.extend(anotados[:8])
        elif len(anotados) > 0:
            off_8 = off_4 = float(np.mean(anotados))
            def_8 = def_4 = float(np.mean(recibidos))
            todos_los_puntajes.extend(anotados)
        else:
            off_8 = off_4 = base_fallback
            def_8 = def_4 = 113.0

        adaptabilidad_ritmo = float(np.std(totales[:8])) if len(totales) >= 3 else 10.0

        ventanas[eq] = {
            "off_R": extrapolacion_richardson(off_8, off_4, p=2),
            "def_R": extrapolacion_richardson(def_8, def_4, p=2),
            "ritmo_total_8": float(np.mean(totales[:8])) if totales else 226.0,
            "adaptabilidad": adaptabilidad_ritmo,
        }

    media_liga = float(np.mean(todos_los_puntajes)) if len(todos_los_puntajes) >= 20 else 113.5
    logging.info(f"📊 Media ofensiva real de la liga calibrada en: {media_liga:.1f} pts/equipo")
    return ventanas, media_liga


def proyectar_gauss_legendre(off_loc, def_loc, off_vis, def_vis, media_liga=113.5, adapt_loc=10.0, adapt_vis=10.0):
    nodos, pesos = np.polynomial.legendre.leggauss(3)

    esp_loc_base = (off_loc + def_vis) / 2.0
    esp_vis_base = (off_vis + def_loc) / 2.0
    base_puntos = esp_loc_base + esp_vis_base

    empuje_ofensivo = ((off_loc - media_liga) + (off_vis - media_liga)) / 2.0
    permeabilidad_def = ((def_loc - media_liga) + (def_vis - media_liga)) / 2.0

    equipo_rapido_presente = max(off_loc, off_vis) >= (media_liga + 3.0) or max(def_loc, def_vis) >= (media_liga + 4.0)
    camaleon_presente = max(adapt_loc, adapt_vis) >= 11.0

    if equipo_rapido_presente and camaleon_presente:
        estilo_dominante = "Acelerado / Adaptativo"
        sesgo_ritmo = 1.0
    elif (empuje_ofensivo + permeabilidad_def) > 1.5:
        estilo_dominante = "Ofensivo"
        sesgo_ritmo = 0.65
    elif (empuje_ofensivo + permeabilidad_def) < -2.5:
        estilo_dominante = "Defensivo"
        sesgo_ritmo = -0.55
    else:
        estilo_dominante = "Equilibrado"
        sesgo_ritmo = 0.15

    valores_f = []
    for x in nodos:
        ajuste_nodo = (empuje_ofensivo + permeabilidad_def) * (1.0 + 0.5 * x) + (sesgo_ritmo * 4.5 * (1.0 + x))
        valores_f.append(base_puntos + ajuste_nodo)

    total_gauss = float(np.sum(pesos * np.array(valores_f)) / 2.0)

    ratio_loc = esp_loc_base / max(base_puntos, 1.0)
    proy_loc = total_gauss * ratio_loc
    proy_vis = total_gauss * (1.0 - ratio_loc)
    return proy_loc, proy_vis, estilo_dominante


# ==============================================================================
# SINCRONIZACIÓN DE TITULARES, RESULTADOS Y LESIONES
# ==============================================================================

def sincronizar_titulares_y_puntajes():
    logging.info("🔄 Sincronizando plantillas y puntajes desde ESPN...")
    tz_mexico = timezone(timedelta(hours=-6))
    hoy = datetime.now(tz_mexico).date()
    meses_abreviados = {
        1: 'ene', 2: 'feb', 3: 'mar', 4: 'abr', 5: 'may', 6: 'jun',
        7: 'jul', 8: 'ago', 9: 'sep', 10: 'oct', 11: 'nov', 12: 'dic'
    }

    df_existente = pd.DataFrame()
    if os.path.exists(ARCHIVO_TITULARES):
        try:
            df_existente = pd.read_csv(ARCHIVO_TITULARES, encoding='utf-8-sig')
        except Exception:
            pass

    fechas_a_procesar = []
    current = hoy - timedelta(days=20)
    while current <= (hoy - timedelta(days=1)):
        col_nombre = f"{current.day} {meses_abreviados[current.month]}"
        fechas_a_procesar.append((current, col_nombre))
        current += timedelta(days=1)

    base_datos_jugadores = {}
    if not df_existente.empty and 'Equipo' in df_existente.columns:
        for _, row in df_existente.iterrows():
            clave = (row.get('Equipo'), row.get('Posicion'), row.get('Jugador'))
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
                                if '-' in valor or valor == '':
                                    continue
                                pts = int(valor)
                                if 0 <= pts <= 75:
                                    clave = (nombre_equipo, posicion, nombre_jugador)
                                    if clave not in base_datos_jugadores:
                                        base_datos_jugadores[clave] = {
                                            'Equipo': nombre_equipo,
                                            'Posicion': posicion,
                                            'Jugador': nombre_jugador
                                        }
                                    base_datos_jugadores[clave][col_nombre] = f"{pts} pts"
                            except ValueError:
                                pass
        except Exception as e:
            logging.error(f"Error sincronizando titulares: {e}")

    filas_finales = list(base_datos_jugadores.values())
    if filas_finales:
        df_nuevo = pd.DataFrame(filas_finales)
        orden_posiciones = {'PG': 1, 'SG': 2, 'SF': 3, 'PF': 4, 'C': 5, 'BENCH': 6}
        if 'Posicion' in df_nuevo.columns:
            df_nuevo['Pos_Rank'] = df_nuevo['Posicion'].map(orden_posiciones).fillna(99)
            df_nuevo = df_nuevo.sort_values(by=['Equipo', 'Pos_Rank']).drop(columns=['Pos_Rank'])
        df_nuevo.to_csv(ARCHIVO_TITULARES, index=False, encoding='utf-8-sig')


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

            events = resp.json().get("events", [])
            for event in events:
                comps = event.get("competitions", [])
                if not comps:
                    continue
                status_type = comps[0].get("status", {}).get("type", {})
                if not status_type.get("completed", False):
                    continue

                competitors = comps[0].get("competitors", [])
                loc_name, vis_name, pts_l, pts_v = "", "", 0, 0
                for comp in competitors:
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


def detectar_lesiones_y_calcular_impacto(event_id, nombre_equipo):
    penizacion_total = 0.0
    alertas_equipo = []
    jugadores_vistos = set()
    url_summary = f"{ESPN_BASE}/summary?event={event_id}"
    try:
        resp = pedido_espn(url_summary, timeout=8, max_retries=3)
        if resp is None or resp.status_code != 200:
            return penizacion_total, alertas_equipo

        data = resp.json()
        injuries = data.get("injuries", [])
        df_titulares = pd.read_csv(ARCHIVO_TITULARES, encoding='utf-8-sig') if os.path.exists(ARCHIVO_TITULARES) else pd.DataFrame()

        for team_inj in injuries:
            team_name = resolver_nombre_equipo(team_inj.get("team", {}).get("displayName", ""))
            if normalizar_texto(nombre_equipo) in normalizar_texto(team_name) or normalizar_texto(team_name) in normalizar_texto(nombre_equipo):
                for inj in team_inj.get("injuries", []):
                    status = inj.get("status", "").upper()
                    multiplicador = 0.25 if "OUT" in status else (
                        0.05 if "QUESTIONABLE" in status or "DAY-TO-DAY" in status or "DOUBTFUL" in status else 0.0
                    )
                    if multiplicador == 0.0:
                        continue

                    jugador = inj.get("athlete", {}).get("displayName", "")
                    if jugador in jugadores_vistos:
                        continue
                    jugadores_vistos.add(jugador)

                    details = inj.get("details", {})
                    motivo_raw = details.get("detail", details.get("type", "No especificado"))
                    motivo_texto = traducir_motivo_lesion(motivo_raw)
                    fecha_retorno = details.get("returnDate", "Por definir")

                    if not df_titulares.empty:
                        candidatos = df_titulares[
                            df_titulares['Jugador'].apply(
                                lambda x: isinstance(x, str) and (
                                    normalizar_texto(x) in normalizar_texto(jugador) or normalizar_texto(jugador) in normalizar_texto(x)
                                )
                            )
                        ]
                        if not candidatos.empty:
                            fila_jug = candidatos.iloc[0]
                            puntos_lista = []
                            for col in df_titulares.columns[3:]:
                                valor = fila_jug.get(col, "")
                                if "pts" in str(valor).lower():
                                    try:
                                        puntos_lista.append(float(str(valor).lower().replace("pts", "").strip()))
                                    except ValueError:
                                        continue
                            if puntos_lista:
                                prom = np.mean(puntos_lista)
                                factor_rol = 1.2 if "PG" in str(fila_jug.get("Posicion", "")).upper() or "SG" in str(fila_jug.get("Posicion", "")).upper() else 1.0
                                impacto_neto = prom * multiplicador * factor_rol
                                penizacion_total += impacto_neto
                                alertas_equipo.append({
                                    "jugador": jugador,
                                    "equipo": nombre_equipo,
                                    "estatus": status,
                                    "motivo": motivo_texto,
                                    "fecha_regreso": fecha_retorno,
                                    "impacto_simulador": f"-{round(impacto_neto, 1)} pts"
                                })

        if len(alertas_equipo) >= 3:
            penizacion_total *= 1.35

    except Exception as e:
        logging.error(f"Error consultando lesiones en ESPN para {nombre_equipo}: {e}")
    return penizacion_total, alertas_equipo


# ==============================================================================
# MOTOR DE APRENDIZAJE AUTOMÁTICO (CALIBRACIÓN DE ERRORES REALES)
# ==============================================================================

def aprender_de_errores_historicos():
    memoria = {
        "sesgo_equipos": {},
        "ventaja_local": 2.5,
        "std_margen": 11.5,
        "std_total": 13.5,
        "ev_minimo": 0.05,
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

        errores_total = []
        errores_margen = []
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
                proy_margen = proy_l - proy_v
                errores_margen.append(real_margen - proy_margen)

                errores_por_equipo.setdefault(loc, []).append(real_l - proy_l)
                errores_por_equipo.setdefault(vis, []).append(real_v - proy_v)

        if len(errores_total) >= 8:
            std_t = float(np.std(errores_total))
            memoria["std_total"] = float(np.clip(std_t, 11.5, 18.5))

        if len(errores_margen) >= 8:
            sesgo_loc = float(np.mean(errores_margen))
            memoria["ventaja_local"] = float(np.clip(sesgo_loc, 0.5, 5.0))
            std_m = float(np.std(errores_margen))
            memoria["std_margen"] = float(np.clip(std_m, 10.5, 16.5))

        for eq, errs in errores_por_equipo.items():
            ultimos = errs[-6:]
            if len(ultimos) >= 2:
                media_err = float(np.mean(ultimos))
                memoria["sesgo_equipos"][eq] = float(np.clip(media_err * 0.35, -5.5, 5.5))

        if "Pred_Ganador" in eval_df.columns:
            aciertos_ml = 0
            for _, r in eval_df.tail(25).iterrows():
                ganador_real = r["Local"] if float(r["Puntaje_Local_Real"]) > float(r["Puntaje_Visita_Real"]) else r["Visitante"]
                if normalizar_texto(str(r["Pred_Ganador"])) == normalizar_texto(str(ganador_real)):
                    aciertos_ml += 1
            tasa_acierto = aciertos_ml / max(len(eval_df.tail(25)), 1)
            if tasa_acierto < 0.58:
                memoria["ev_minimo"] = 0.08

        logging.info(
            f"🧠 Aprendizaje aplicado ({len(eval_df)} juegos): Localía={memoria['ventaja_local']:+.2f} pts | "
            f"StdMargen={memoria['std_margen']:.1f} | StdTotal={memoria['std_total']:.1f} | "
            f"Equipos calibrados={len(memoria['sesgo_equipos'])}"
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
        eval_df = df_hist[df_hist["Puntaje_Local_Real"].notna()].tail(50) if "Puntaje_Local_Real" in df_hist.columns else pd.DataFrame()
        if len(eval_df) < 8:
            return [1.0, 1.0, 1.0]
        resultado = minimize(
            funcion_costo_historico,
            [1.0, 1.0, 1.0],
            args=(eval_df,),
            method="SLSQP",
            bounds=[(0.92, 1.08), (0.92, 1.08), (0.94, 1.06)]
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


def obtener_cartelera_y_boxscore_avanzado(memoria_aprendizaje, dias_adelante=2):
    partidos = []
    tz_mexico = timezone(timedelta(hours=-6))
    hoy_dt = datetime.now(tz_mexico).date()

    ventanas_richardson, media_liga = obtener_ventanas_richardson_espn(TIERS_BASE_EQUIPOS, dias_atras=22)
    sesgos_eq = memoria_aprendizaje.get("sesgo_equipos", {})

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

            events = response.json().get("events", [])
            for event in events:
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

                pen_loc, alert_loc = detectar_lesiones_y_calcular_impacto(event_id, local_team)
                pen_vis, alert_vis = detectar_lesiones_y_calcular_impacto(event_id, visitante_team)
                todas_las_alertas.extend(alert_loc + alert_vis)

                # Fatiga back-to-back suavizada para evitar doble castigo frente a la línea de Vegas
                fatiga_loc = 1.0 if local_team in equipos_b2b else 0.0
                fatiga_vis = 1.5 if visitante_team in equipos_b2b else 0.0
                ajuste_aprendido_loc = sesgos_eq.get(local_team, 0.0)
                ajuste_aprendido_vis = sesgos_eq.get(visitante_team, 0.0)

                off_loc_ajustada = max(92.0, r_loc["off_R"] - pen_loc - fatiga_loc + ajuste_aprendido_loc)
                off_vis_ajustada = max(92.0, r_vis["off_R"] - pen_vis - fatiga_vis + ajuste_aprendido_vis)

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
                tiene_odds_reales = False

                odds_info = comp_data.get("odds", [])
                if odds_info:
                    o0 = odds_info[0]
                    if o0.get("overUnder") is not None:
                        try:
                            val_ou = float(o0.get("overUnder"))
                            if 205.0 <= val_ou <= 265.0:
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
                    ml_loc_raw = home_odds.get("moneyLine")
                    ml_vis_raw = away_odds.get("moneyLine")

                    if ml_loc_raw is not None:
                        momio_ml_local = americano_a_decimal(ml_loc_raw, 1.85)
                    elif tiene_spread_real:
                        momio_ml_local = estimar_momios_desde_spread(spread_local)

                    if ml_vis_raw is not None:
                        momio_ml_visita = americano_a_decimal(ml_vis_raw, 1.95)
                    elif tiene_spread_real:
                        momio_ml_visita = estimar_momios_desde_spread(-spread_local)

                    momio_spread_local = americano_a_decimal(home_odds.get("spreadOdds", home_odds.get("price", -110)), 1.90)
                    momio_spread_visita = americano_a_decimal(away_odds.get("spreadOdds", away_odds.get("price", -110)), 1.90)

                if linea_apuesta is None:
                    linea_apuesta = round(max(212.0, min(245.0, (off_loc_ajustada + off_vis_ajustada + r_loc["def_R"] + r_vis["def_R"]) / 2.0)), 1)

                partidos.append({
                    "fecha": fecha_str_iso,
                    "event_id": event_id,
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
                })
        except Exception as e:
            logging.error(f"Error procesando cartelera ({fecha_str_iso}): {e}")

    contexto_nlp = analizar_contexto_nlp_jornada(partidos, todas_las_alertas)
    for p in partidos:
        llave = f"{p['local']} vs {p['visitante']}"
        info_nlp = contexto_nlp.get(llave, {})
        adj_l = float(info_nlp.get("ajuste_local", 0.0))
        adj_v = float(info_nlp.get("ajuste_visita", 0.0))
        p["stats_loc"]["PTS_OFENSIVA"] = max(90.0, p["stats_loc"]["PTS_OFENSIVA"] + adj_l)
        p["stats_vis"]["PTS_OFENSIVA"] = max(90.0, p["stats_vis"]["PTS_OFENSIVA"] + adj_v)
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
):
    std_margen = memoria_aprendizaje.get("std_margen", 11.5)
    std_total = memoria_aprendizaje.get("std_total", 13.5)
    ev_minimo = memoria_aprendizaje.get("ev_minimo", 0.05)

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

    # 1. MONEYLINE: Si paga cuota decente (>= 1.48), priorizar ML directo sin arriesgar puntos
    if 1.48 <= momio_fav_ml <= 2.15 and prob_ml_fav >= 0.62 and ev_ml_fav >= 0.02:
        candidatos_lado.append({
            "tipo": "Moneyline Seguro",
            "texto": f"{fav_casa} a Ganar (ML) @ {momio_fav_ml:.2f}",
            "detalle": f"Cuota rentable sin arriesgar hándicap · Prob. {prob_ml_fav*100:.1f}% · EV +{ev_ml_fav*100:.1f}%",
            "prob": prob_ml_fav,
            "ev": ev_ml_fav,
            "momio": momio_fav_ml,
            "score": (prob_ml_fav * (1.0 + ev_ml_fav)) + 0.12,
        })

    # 2. HÁNDICAP NEGATIVO REBAJADO (Alt Spread)
    if margen_fav_casa >= 6.5:
        linea_segura_ideal = -max(3.5, round((margen_fav_casa - 4.5) * 2.0) / 2.0)
        candidatos_neg = sorted({spread_fav, linea_segura_ideal, -4.5, -5.5, -6.5})

        for linea_eval in candidatos_neg:
            if linea_eval >= -2.5:
                continue
            if abs(linea_eval) > (margen_fav_casa - 3.5):
                continue

            puntos_comprados = max(0.0, linea_eval - spread_fav)
            momio_eval = estimar_momio_ajustado(momio_fav_spread, puntos_comprados)
            if not (1.35 <= momio_eval <= 2.05):
                continue

            prob_cov = float(norm.cdf((margen_fav_casa + linea_eval) / std_margen))
            ev_cov = (prob_cov * momio_eval) - 1.0
            if prob_cov >= 0.58 and ev_cov >= 0.01:
                es_rebajado = puntos_comprados > 0.5
                etiqueta = "Hándicap Alternativo Seguro (-)" if es_rebajado else "Hándicap Favorito (-)"
                bonus_ml_bajo = 0.15 if momio_fav_ml < 1.48 else 0.0
                candidatos_lado.append({
                    "tipo": etiqueta,
                    "texto": f"{fav_casa} Hándicap ({linea_eval:+.1f}) @ ~{momio_eval:.2f}",
                    "detalle": (
                        f"ML muy bajo ({momio_fav_ml:.2f}x) -> línea rebajada con colchón · "
                        f"Prob. cubrir {prob_cov*100:.1f}% (Proy: {fav_casa} +{margen_fav_casa:.1f})"
                    ) if momio_fav_ml < 1.48 else (
                        f"Prob. cubrir {prob_cov*100:.1f}% · EV +{ev_cov*100:.1f}% (Proy: {fav_casa} +{margen_fav_casa:.1f})"
                    ),
                    "prob": prob_cov,
                    "ev": ev_cov,
                    "momio": momio_eval,
                    "score": (prob_cov * (1.0 + ev_cov)) + bonus_ml_bajo,
                })

    # 3. UNDERDOG (+): Con Filtro de Humildad (Gravedad de Vegas)
    if tiene_spread_real:
        margen_dog_casa = -margen_fav_casa
        diferencia_masiva = abs(margen_fav_casa - abs(spread_fav))

        if spread_fav <= -3.5 and diferencia_masiva >= 6.5:
            trampa_vegas = True
        else:
            for extra in [0.0, 3.5]:
                linea_dog_eval = spread_dog + extra
                momio_eval = estimar_momio_ajustado(momio_dog_spread, extra)
                if not (1.40 <= momio_eval <= 2.00):
                    continue
                prob_cov = float(norm.cdf((margen_dog_casa + linea_dog_eval) / std_margen))
                ev_cov = (prob_cov * momio_eval) - 1.0
                if prob_cov >= 0.65 and ev_cov >= (ev_minimo + 0.03):
                    etiqueta = "Underdog Valor Casa (+)" if extra == 0 else "Underdog Protegido (+)"
                    candidatos_lado.append({
                        "tipo": etiqueta,
                        "texto": f"{dog_casa} Hándicap (+{linea_dog_eval:.1f}) @ {momio_eval:.2f}",
                        "detalle": f"Prob. cubrir {prob_cov*100:.1f}% · EV +{ev_cov*100:.1f}% (Casa fav: {fav_casa} {spread_fav:+.1f})",
                        "prob": prob_cov,
                        "ev": ev_cov,
                        "momio": momio_eval,
                        "score": prob_cov * (1.0 + ev_cov),
                    })

            prob_ml_dog = 1.0 - prob_ml_fav
            ev_ml_dog = (prob_ml_dog * momio_dog_ml) - 1.0
            if 1.48 <= momio_dog_ml <= 2.15 and prob_ml_dog >= 0.60 and ev_ml_dog >= (ev_minimo + 0.04):
                candidatos_lado.append({
                    "tipo": "Underdog Moneyline",
                    "texto": f"{dog_casa} a Ganar (ML) @ {momio_dog_ml:.2f}",
                    "detalle": f"Prob. modelo {prob_ml_dog*100:.1f}% · EV +{ev_ml_dog*100:.1f}%",
                    "prob": prob_ml_dog,
                    "ev": ev_ml_dog,
                    "momio": momio_dog_ml,
                    "score": (prob_ml_dog * (1.0 + ev_ml_dog)) + 0.12,
                })

    candidatos_lado.sort(key=lambda x: x["score"], reverse=True)

    # 4. TOTALES (OVER / UNDER): Filtro asimétrico basado en auditoría real
    mejor_total = None
    diferencia_ou = promedio_simulado - linea_apuesta
    if tiene_odds_reales and abs(spread_local) < 11.5:
        es_over = diferencia_ou > 0

        cumple_filtro_ou = (
            (es_over and 6.5 <= diferencia_ou <= 18.0) or
            (not es_over and -18.0 <= diferencia_ou <= -9.5 and estilo_dominante == "Defensivo")
        )

        if cumple_filtro_ou:
            tipo_ou = "Altas (Over)" if es_over else "Bajas (Under)"
            linea_ou_segura = round(linea_apuesta - 3.0, 1) if es_over else round(linea_apuesta + 3.0, 1)
            momio_ou_est = estimar_momio_ajustado(1.90, 3.0)
            prob_ou = (
                float(norm.cdf((promedio_simulado - linea_ou_segura) / std_total))
                if es_over else
                float(norm.cdf((linea_ou_segura - promedio_simulado) / std_total))
            )
            ev_ou = (prob_ou * momio_ou_est) - 1.0
            prob_min_req = 0.62 if es_over else 0.68

            if 1.40 <= momio_ou_est <= 2.00 and prob_ou >= prob_min_req and ev_ou >= ev_minimo:
                mejor_total = {
                    "tipo": f"Totales {tipo_ou}",
                    "texto": f"{tipo_ou} ({linea_ou_segura}) @ ~{momio_ou_est:.2f}",
                    "detalle": f"Proyección: {promedio_simulado:.1f} vs Casa: {linea_apuesta} · Prob. {prob_ou*100:.1f}% · Ritmo {estilo_dominante}",
                    "prob": prob_ou,
                    "ev": ev_ou,
                    "momio": momio_ou_est,
                    "score": prob_ou * (1.0 + ev_ou),
                }

    return candidatos_lado, mejor_total, fav_casa, spread_fav, trampa_vegas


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
):
    candidatos_lado, mejor_total, fav_casa, spread_fav, trampa_vegas = evaluar_oportunidades_financieras(
        local, visitante, margen_proyectado, promedio_simulado, linea_apuesta,
        tiene_odds_reales, spread_local, momio_ml_local, momio_ml_visita,
        momio_spread_local, momio_spread_visita, memoria_aprendizaje,
        estilo_dominante=estilo_dominante, tiene_spread_real=tiene_spread_real
    )

    margen_abs = abs(margen_proyectado)
    etiqueta_linea = f"Línea casa: <b>{fav_casa} ({spread_fav:+.1f})</b>" if tiene_spread_real else f"Línea est. modelo: <b>{fav_casa} ({spread_fav:+.1f})</b>"
    lineas = [
        f"• <b>Análisis:</b> Modelo proyecta <b>{pred_ganador}</b> (+{margen_abs:.1f} pts) · {etiqueta_linea}."
    ]

    mejor_pick_parley = None

    if candidatos_lado:
        top = candidatos_lado[0]
        mejor_pick_parley = top
        lineas.append(
            f"🎯 <b>Apuesta Recomendada ({top['tipo']}):</b> <b>{top['texto']}</b> ({top['detalle']})"
        )
    elif trampa_vegas:
        lineas.append(
            f"🛑 <b>Veredicto Lado (Filtro de Humildad):</b> Divergencia extrema contra Las Vegas ({fav_casa} {spread_fav:+.1f}). Posible trampa del mercado. <i>Evitar lado.</i>"
        )
    else:
        lineas.append(
            "🛑 <b>Veredicto Lado:</b> Sin ventaja matemática o momios fuera de rango (1.48+ ML / 1.35–2.05 Hándicap). <i>Evitar lado.</i>"
        )

    if mejor_total:
        if mejor_pick_parley is None or mejor_total["score"] > mejor_pick_parley["score"]:
            mejor_pick_parley = mejor_total
        lineas.append(
            f"🎯 <b>Alternativa Totales (Alta Confianza):</b> <b>{mejor_total['texto']}</b> [{mejor_total['detalle']}]"
        )

    if nlp_resumen:
        lineas.append(f"📰 <b>Contexto NLP:</b> <i>{nlp_resumen}</i>")

    return "<br>".join(lineas), mejor_pick_parley


def simular_monte_carlo_con_rotacion(partido, pesos_optimos, memoria_aprendizaje):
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
    nlp_resumen = partido.get("nlp_resumen", "")

    off_loc = stats_loc["PTS_OFENSIVA"] * stats_loc["FACTOR_FORMA"]
    off_vis = stats_vis["PTS_OFENSIVA"] * stats_vis["FACTOR_FORMA"]
    def_loc = stats_loc.get("DEF_PROPIA", stats_vis.get("DEF_R_RIVAL", 113.5))
    def_vis = stats_vis.get("DEF_PROPIA", stats_loc.get("DEF_R_RIVAL", 113.5))
    media_liga = stats_loc.get("MEDIA_LIGA", 113.5)
    adapt_loc = stats_loc.get("ADAPTABILIDAD", 10.0)
    adapt_vis = stats_vis.get("ADAPTABILIDAD", 10.0)

    proy_loc_gauss, proy_vis_gauss, estilo_dominante = proyectar_gauss_legendre(
        off_loc, def_loc, off_vis, def_vis,
        media_liga=media_liga, adapt_loc=adapt_loc, adapt_vis=adapt_vis
    )

    proyeccion_loc_final = proy_loc_gauss * pesos_optimos[0] * pesos_optimos[2]
    proyeccion_vis_final = proy_vis_gauss * pesos_optimos[1] * pesos_optimos[2]

    multiplicador_ritmo = stats_loc.get("RITMO", 1.0)
    ventaja_local = memoria_aprendizaje.get("ventaja_local", 2.5)
    std_margen = memoria_aprendizaje.get("std_margen", 11.5)

    n_sims = 2000
    np.random.seed(int(datetime.now().timestamp()) % 1000000)
    puntos_locales_sim = np.clip(np.random.normal(proyeccion_loc_final * multiplicador_ritmo, 9.5, n_sims), 80, 155)
    puntos_visitas_sim = np.clip(np.random.normal(proyeccion_vis_final * multiplicador_ritmo, 9.5, n_sims), 80, 155)
    total_puntos_sim = puntos_locales_sim + puntos_visitas_sim

    promedio_simulado = float(np.mean(total_puntos_sim))
    prob_over = float(np.sum(total_puntos_sim > linea_apuesta) / n_sims * 100)

    margen_proyectado = (proyeccion_loc_final + ventaja_local) - proyeccion_vis_final
    prob_local = 1.0 / (1.0 + np.exp(-margen_proyectado / std_margen))
    prob_ganador_pct = max(prob_local, 1.0 - prob_local) * 100.0
    pred_ganador = local if prob_local >= 0.5 else visitante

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
    )

    if mejor_pick_parley and mejor_pick_parley["prob"] >= 0.65:
        semaforo_ganador = "🟢 VERDE (Alta Confiabilidad)"
    elif mejor_pick_parley:
        semaforo_ganador = "🟡 AMARILLO (Valor Moderado)"
    else:
        semaforo_ganador = "🔴 ROJO (Sin Valor / Evitar)"

    distancia_linea = abs(promedio_simulado - linea_apuesta)
    if tiene_odds_reales and abs(spread_local) < 11.5 and 7.0 <= distancia_linea <= 18.0:
        semaforo_puntos = "🟢 GRAN VALOR (Divergencia Fuerte vs Vegas)"
    elif tiene_odds_reales and abs(spread_local) < 11.5 and distancia_linea >= 4.0:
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
    logging.info("🤖 Iniciando ejecución autónoma con aprendizaje real + NLP...")
    sincronizar_titulares_y_puntajes()
    actualizar_resultados_historicos_desde_espn()
    memoria_aprendida = aprender_de_errores_historicos()
    pesos_calibrados = optimizar_pesos_modelo()
    partidos_cartelera = obtener_cartelera_y_boxscore_avanzado(memoria_aprendida, dias_adelante=2)

    if not partidos_cartelera:
        logging.warning("No hubo partidos en cartelera o la API no respondió; no se registran predicciones artificiales.")
    else:
        nuevos_registros = [simular_monte_carlo_con_rotacion(p, pesos_calibrados, memoria_aprendida) for p in partidos_cartelera]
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

    logging.info("✨ ¡Proceso completado con éxito!")
