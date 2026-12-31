from datetime import datetime, timezone, timedelta
import json
import logging
import os
import unicodedata
import numpy as np
import pandas as pd
import requests

from memoria_equipos_nba import obtener_perfil_jugador_memoria

ODDS_API_BASE = "https://api.the-odds-api.com/v4/sports"
BOOKMAKERS_PREFERIDOS = ["pinnacle", "draftkings", "fanduel", "betmgm", "betrivers"]
CACHE_ODDS_FILE = "cache_odds_api.json"
ARCHIVO_AUDITORIA_PROPS = "historial_props.csv"
MAX_MOMIO_SEGURO = 1.80

ESTADIOS_TECHADOS_NFL = {
    "falcons", "saints", "vikings", "lions", "cowboys",
    "texans", "colts", "cardinals", "rams", "chargers", "raiders",
}


def _hoy_mx():
    return datetime.now(timezone(timedelta(hours=-6))).strftime("%Y-%m-%d")


def _norm(texto):
    if not isinstance(texto, str):
        return ""
    return "".join(
        c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn"
    ).lower().strip()


def _obtener_api_keys():
    keys = []
    for env_name in ("ODDS_API_KEY", "ODDS_API_KEY_2"):
        k = os.environ.get(env_name, "").strip()
        if k and k not in keys:
            keys.append(k)
    return keys


def _cargar_cache():
    hoy = _hoy_mx()
    if os.path.exists(CACHE_ODDS_FILE):
        try:
            with open(CACHE_ODDS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and data.get("fecha") == hoy:
                data.setdefault("lineas", {})
                data.setdefault("props", {})
                return data
        except Exception:
            pass
    return {"fecha": hoy, "lineas": {}, "props": {}}


def _guardar_cache(cache):
    try:
        with open(CACHE_ODDS_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logging.warning(f"⚠️ No se pudo guardar {CACHE_ODDS_FILE}: {e}")


def _request_odds_api(url, params_base, timeout=15, etiqueta="The Odds API"):
    keys = _obtener_api_keys()
    if not keys:
        logging.info("ℹ️ Sin claves ODDS_API_KEY configuradas. Usando líneas de respaldo (ESPN).")
        return None

    for idx, api_key in enumerate(keys, start=1):
        params = dict(params_base)
        params["apiKey"] = api_key
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                if idx > 1:
                    logging.info(f"🔄 {etiqueta}: usando cuenta de respaldo (ODDS_API_KEY_{idx}).")
                return resp.json()
            if resp.status_code in (401, 429):
                logging.warning(
                    f"⚠️ {etiqueta}: clave #{idx} sin créditos o rechazada (HTTP {resp.status_code}). Probando respaldo..."
                )
                continue
            logging.warning(f"⚠️ {etiqueta} respondió HTTP {resp.status_code}.")
            return None
        except Exception as e:
            logging.warning(f"⚠️ Error consultando {etiqueta} con clave #{idx}: {e}")
    return None


def _seleccionar_bookmaker(bookmakers):
    if not bookmakers:
        return None
    por_clave = {b.get("key", "").lower(): b for b in bookmakers}
    for pref in BOOKMAKERS_PREFERIDOS:
        if pref in por_clave:
            return por_clave[pref]
    return bookmakers[0]


def _obtener_def_rival(equipo_jugador, local, visitante, def_loc, def_vis, media_liga):
    eq_n = _norm(equipo_jugador)
    loc_n = _norm(local)
    vis_n = _norm(visitante)
    if loc_n and (eq_n in loc_n or loc_n in eq_n):
        return float(def_vis)
    if vis_n and (eq_n in vis_n or vis_n in eq_n):
        return float(def_loc)
    return float(media_liga)


def _obtener_nombre_rival(equipo_jugador, local, visitante):
    eq_n = _norm(equipo_jugador)
    loc_n = _norm(local)
    vis_n = _norm(visitante)
    if loc_n and (eq_n in loc_n or loc_n in eq_n):
        return visitante
    if vis_n and (eq_n in vis_n or vis_n in eq_n):
        return local
    return ""


def _es_equipo_local(equipo_jugador, local):
    eq_n = _norm(equipo_jugador)
    loc_n = _norm(local)
    return bool(loc_n and (eq_n in loc_n or loc_n in eq_n))


def _pertenece_al_partido(equipo_jugador, local, visitante):
    eq_n = _norm(equipo_jugador)
    loc_n = _norm(local)
    vis_n = _norm(visitante)
    if not eq_n:
        return False
    en_loc = bool(loc_n and (eq_n in loc_n or loc_n in eq_n))
    en_vis = bool(vis_n and (eq_n in vis_n or vis_n in eq_n))
    return en_loc or en_vis


# ==============================================================================
# 1. PROMEDIO RECORTADO + PONDERACIÓN POR RECENCIA (ELIMINA PICOS ATÍPICOS)
# ==============================================================================
def _proyeccion_robusta(valores):
    """
    `valores` debe venir ordenado del juego más reciente al más antiguo.
    Quita el máximo y el mínimo (trimmed mean) y pondera 50% últimos 3 juegos + 50% base limpia.
    """
    arr = [float(v) for v in valores]
    if not arr:
        return 0.0
    if len(arr) <= 3:
        return float(np.mean(arr))

    ordenados = sorted(arr)
    trim_mean = float(np.mean(ordenados[1:-1])) if len(ordenados) >= 5 else float(np.mean(ordenados))

    tope_pico = ordenados[-2] if len(ordenados) >= 4 else ordenados[-1]
    recientes_cap = [min(v, tope_pico) for v in arr[:3]]
    rec_mean = float(np.mean(recientes_cap))

    return float(0.50 * rec_mean + 0.50 * trim_mean)


# ==============================================================================
# 2. DEFENSA POR CATEGORÍA REAL EN NFL (DvP USANDO COLUMNA 'Rival')
# ==============================================================================
def _calcular_factor_dvp_nfl(df_jugadores, rival_nombre, categoria, col_stat):
    """Calcula cuánto permite el rival en una categoría exacta vs el promedio de la liga."""
    if (
        df_jugadores is None
        or df_jugadores.empty
        or "Rival" not in df_jugadores.columns
        or not rival_nombre
        or col_stat not in df_jugadores.columns
    ):
        return None, None

    df_cat = df_jugadores[df_jugadores["Categoria"] == categoria]
    if df_cat.empty:
        return None, None

    por_juego = df_cat.groupby(["Event_ID", "Rival"])[col_stat].sum().reset_index()
    if len(por_juego) < 10:
        return None, None

    media_liga_cat = float(por_juego[col_stat].mean())
    if media_liga_cat <= 0:
        return None, None

    riv_n = _norm(rival_nombre)
    df_riv = por_juego[por_juego["Rival"].apply(lambda x: riv_n in _norm(str(x)) or _norm(str(x)) in riv_n)]
    if len(df_riv) < 2:
        return None, None

    prom_rival_cat = float(df_riv[col_stat].mean())
    factor_dvp = float(np.clip(prom_rival_cat / media_liga_cat, 0.72, 1.22))
    return factor_dvp, prom_rival_cat


def _detectar_especialidad_nfl(df_j):
    if df_j is None or df_j.empty:
        return None

    df_pass = df_j[df_j["Categoria"] == "passing"].head(6)
    if not df_pass.empty and df_pass["Yardas"].mean() >= 100.0:
        return "passing"

    df_kick = df_j[df_j["Categoria"] == "kicking"].head(6)
    if not df_kick.empty and "FG_Intentados" in df_kick.columns and df_kick["FG_Intentados"].mean() >= 1.0:
        return "kicking"

    df_rush = df_j[df_j["Categoria"] == "rushing"].head(6)
    df_rec = df_j[df_j["Categoria"] == "receiving"].head(6)

    prom_car = float(df_rush["Acarreos"].mean()) if not df_rush.empty else 0.0
    prom_rush_yds = float(df_rush["Yardas"].mean()) if not df_rush.empty else 0.0
    prom_tgts = float(df_rec["Targets"].mean()) if not df_rec.empty else 0.0
    prom_rec_yds = float(df_rec["Yardas"].mean()) if not df_rec.empty else 0.0

    if prom_car >= 8.0 or (prom_car >= 5.0 and prom_rush_yds > prom_rec_yds):
        return "rushing"
    if prom_tgts >= 4.0 and prom_car < 5.0:
        return "receiving"
    return None


def obtener_lineas_principales(sport_key="basketball_nba"):
    cache = _cargar_cache()
    if sport_key in cache["lineas"] and cache["lineas"][sport_key]:
        guardado = cache["lineas"][sport_key]
        resultado_cache = {}
        for k_str, info in guardado.items():
            if "||" in k_str:
                h_k, a_k = k_str.split("||", 1)
                resultado_cache[(h_k, a_k)] = info
        logging.info(f"♻️ Caché diario ({sport_key}): {len(resultado_cache)} partidos cargados (0 créditos gastados).")
        return resultado_cache

    url = f"{ODDS_API_BASE}/{sport_key}/odds"
    params = {
        "regions": "us",
        "markets": "h2h,spreads,totals",
        "oddsFormat": "decimal",
    }

    eventos = _request_odds_api(url, params, timeout=15, etiqueta=f"The Odds API ({sport_key})")
    if not eventos:
        return {}

    resultado = {}
    para_cache = {}
    for ev in eventos:
        event_id = ev.get("id", "")
        home_raw = ev.get("home_team", "")
        away_raw = ev.get("away_team", "")
        bm = _seleccionar_bookmaker(ev.get("bookmakers", []))
        if not bm:
            continue

        info = {
            "odds_event_id": event_id,
            "bookmaker": bm.get("title", "Casa"),
            "home_team": home_raw,
            "away_team": away_raw,
            "ml_home": None,
            "ml_away": None,
            "spread_home": None,
            "spread_home_odds": 1.90,
            "spread_away_odds": 1.90,
            "total_line": None,
            "over_odds": 1.90,
            "under_odds": 1.90,
        }

        for m in bm.get("markets", []):
            key = m.get("key")
            outcomes = m.get("outcomes", [])
            if key == "h2h":
                for o in outcomes:
                    if _norm(o.get("name")) == _norm(home_raw):
                        info["ml_home"] = float(o.get("price", 1.90))
                    elif _norm(o.get("name")) == _norm(away_raw):
                        info["ml_away"] = float(o.get("price", 1.90))
            elif key == "spreads":
                for o in outcomes:
                    if _norm(o.get("name")) == _norm(home_raw):
                        info["spread_home"] = float(o.get("point", 0.0))
                        info["spread_home_odds"] = float(o.get("price", 1.90))
                    elif _norm(o.get("name")) == _norm(away_raw):
                        info["spread_away_odds"] = float(o.get("price", 1.90))
            elif key == "totals":
                for o in outcomes:
                    if _norm(o.get("name")) == "over":
                        info["total_line"] = float(o.get("point", 0.0))
                        info["over_odds"] = float(o.get("price", 1.90))
                    elif _norm(o.get("name")) == "under":
                        info["under_odds"] = float(o.get("price", 1.90))

        h_n, a_n = _norm(home_raw), _norm(away_raw)
        resultado[(h_n, a_n)] = info
        para_cache[f"{h_n}||{a_n}"] = info

    if para_cache:
        cache["lineas"][sport_key] = para_cache
        _guardar_cache(cache)

    logging.info(f"✅ The Odds API ({sport_key}): {len(resultado)} partidos con líneas reales cargadas y guardadas en caché.")
    return resultado


def buscar_linea_partido(mapa_odds, local, visitante):
    loc_n, vis_n = _norm(local), _norm(visitante)
    for (h_key, a_key), info in mapa_odds.items():
        if (loc_n in h_key or h_key in loc_n) and (vis_n in a_key or a_key in vis_n):
            return info
    return None


def obtener_player_props(sport_key, odds_event_id, mercados):
    if not odds_event_id:
        return []

    cache = _cargar_cache()
    llave_prop = f"{sport_key}_{odds_event_id}"
    if llave_prop in cache["props"]:
        return cache["props"][llave_prop]

    url = f"{ODDS_API_BASE}/{sport_key}/events/{odds_event_id}/odds"
    params = {
        "regions": "us",
        "markets": ",".join(mercados),
        "oddsFormat": "decimal",
    }

    data = _request_odds_api(url, params, timeout=12, etiqueta=f"Props ({sport_key})")
    if not data:
        return []

    bm = _seleccionar_bookmaker(data.get("bookmakers", []))
    if not bm:
        cache["props"][llave_prop] = []
        _guardar_cache(cache)
        return []

    props_agrupados = {}
    for m in bm.get("markets", []):
        m_key = m.get("key")
        for o in m.get("outcomes", []):
            jugador = str(o.get("description", "")).strip()
            lado = _norm(o.get("name", ""))
            linea = o.get("point")
            precio = float(o.get("price", 0.0))
            if not jugador or precio <= 1.01:
                continue

            linea_val = float(linea) if linea is not None else 0.5
            clave = (m_key, jugador, linea_val)
            entry = props_agrupados.setdefault(
                clave,
                {
                    "mercado": m_key,
                    "jugador": jugador,
                    "linea": linea_val,
                    "over_odds": None,
                    "under_odds": None,
                    "bookmaker": bm.get("title", "Casa"),
                },
            )
            if lado in ("over", "yes"):
                entry["over_odds"] = precio
            elif lado in ("under", "no"):
                entry["under_odds"] = precio

    lista_props = list(props_agrupados.values())
    cache["props"][llave_prop] = lista_props
    _guardar_cache(cache)
    return lista_props


# ==============================================================================
# MOTOR DE PATRONES NBA (TRIMMED MEAN + RECENCIA + MEMORIA DE EQUIPOS)
# ==============================================================================
def evaluar_patrones_props_nba(
    props_lista,
    df_jugadores_nba,
    spread_abs=0.0,
    jugadores_fuera=None,
    local="",
    visitante="",
    def_loc=113.5,
    def_vis=113.5,
    media_liga=113.5,
    es_torneo=False,
    equipos_b2b=None,
    total_vegas=224.0,
    spread_local=0.0,
    equipos_juegan_manana=None,
    memoria_equipos=None,
):
    if not props_lista or df_jugadores_nba is None or df_jugadores_nba.empty:
        return []

    fuera_set = {_norm(j) for j in (jugadores_fuera or set())}
    b2b_set = {_norm(e) for e in (equipos_b2b or set())}
    manana_set = {_norm(e) for e in (equipos_juegan_manana or set())}
    duelo_parejo = spread_abs <= 5.5

    estrellas_fuera_por_equipo = {}
    if "PTS" in df_jugadores_nba.columns:
        for (eq_g, jug_g), grp in df_jugadores_nba.groupby(["Equipo", "Jugador"]):
            if _norm(str(jug_g)) not in fuera_set:
                continue
            grp_ok = grp[grp["MIN"] >= 16].head(8)
            if len(grp_ok) >= 3 and grp_ok["PTS"].mean() >= 19.0:
                estrellas_fuera_por_equipo.setdefault(_norm(str(eq_g)), []).append(str(jug_g))

    mapa_mercado = {
        "player_points": ("PTS", "pts", 1.5, 6.5),
        "player_rebounds": ("REB", "reb", 0.8, 3.0),
        "player_assists": ("AST", "ast", 0.8, 2.6),
        "player_points_rebounds_assists": ("PRA", "PRA", 2.2, 7.2),
    }

    factor_ritmo = float(np.clip(total_vegas / max(media_liga * 2.0, 200.0), 0.94, 1.06))

    candidatos = []
    for prop in props_lista:
        mercado = prop["mercado"]
        if mercado not in mapa_mercado:
            continue

        jug = prop["jugador"]
        jug_n = _norm(jug)
        if jug_n in fuera_set:
            continue

        col_stat, unidad, margen_min, std_max = mapa_mercado[mercado]
        if col_stat not in df_jugadores_nba.columns:
            continue

        df_j_raw = df_jugadores_nba[df_jugadores_nba["Jugador"].apply(lambda x: _norm(str(x)) == jug_n)]
        if df_j_raw.empty:
            continue

        equipo_jug = str(df_j_raw.iloc[0].get("Equipo", ""))
        eq_jug_n = _norm(equipo_jug)
        if (local or visitante) and not _pertenece_al_partido(equipo_jug, local, visitante):
            continue
        df_j = df_j_raw[df_j_raw["Equipo"].apply(lambda x: _norm(str(x)) == eq_jug_n)]
        df_j = df_j[df_j["MIN"] >= 16].head(8)
        if len(df_j) < 4:
            continue

        def_rival = _obtener_def_rival(equipo_jug, local, visitante, def_loc, def_vis, media_liga)
        factor_rival = float(np.clip(def_rival / max(media_liga, 90.0), 0.84, 1.12))

        es_loc = _es_equipo_local(equipo_jug, local)
        spread_equipo = spread_local if es_loc else -spread_local

        prom_pts_jug = float(df_j["PTS"].mean()) if "PTS" in df_j.columns else 0.0
        linea = prop["linea"]
        es_superestrella = (
            prom_pts_jug >= 23.0
            or (col_stat == "PTS" and linea >= 24.0)
            or (col_stat == "PRA" and linea >= 35.0)
        )
        es_estrella = es_superestrella or (prom_pts_jug >= 19.5) or (col_stat == "PTS" and linea >= 20.5)
        es_jugador_rol = prom_pts_jug < 16.5

        fav_paliza = spread_equipo <= -9.5
        juega_manana = any(eq_jug_n in m or m in eq_jug_n for m in manana_set) if eq_jug_n else False
        riesgo_descanso_estrella = es_estrella and (fav_paliza and juega_manana)

        # --- FILTRO Y BONIFICACION DESDE LA MEMORIA DE EQUIPOS ---
        perfil_mem = obtener_perfil_jugador_memoria(memoria_equipos, equipo_jug, jug)
        ajuste_score_mem = 0.0
        nota_mem_prop = ""

        if perfil_mem:
            tasa_hist = perfil_mem.get("tasa_acierto_prop")
            muestra_hist = perfil_mem.get("muestra_props", 0)
            if tasa_hist is not None and muestra_hist >= 3:
                if tasa_hist < 0.55:
                    continue
                elif tasa_hist >= 0.75:
                    ajuste_score_mem += 6.0
                    nota_mem_prop = f"🧠 Hist {tasa_hist*100:.0f}% ({muestra_hist})"

        if memoria_equipos and es_estrella and spread_equipo <= -8.5:
            ficha_eq = memoria_equipos.get("equipos", {}).get(equipo_jug, {})
            if ficha_eq.get("identidad", {}).get("riesgo_banca_rival_debil"):
                riesgo_descanso_estrella = True

        min_prom = _proyeccion_robusta(df_j["MIN"].astype(float).tolist())
        min_esp = min_prom
        if riesgo_descanso_estrella:
            min_esp = max(22.0, min_prom - 4.0)
        elif duelo_parejo:
            min_esp = min(40.0, min_prom + (2.0 if es_torneo else 1.0))
        elif spread_abs >= 10.5:
            min_esp = max(22.0, min_prom - 2.0)

        rates = (df_j[col_stat].astype(float) / df_j["MIN"].astype(float)).tolist()
        rate_robusto = _proyeccion_robusta(rates)
        proy_base_min = rate_robusto * min_esp

        estrellas_out = estrellas_fuera_por_equipo.get(eq_jug_n, [])
        factor_uso = 1.0
        if estrellas_out and prom_pts_jug >= 10.0:
            impulso = 0.12 if col_stat in ("PTS", "PRA") else 0.08
            factor_uso = min(1.18, 1.0 + impulso * len(estrellas_out))

        es_b2b = any(eq_jug_n in b or b in eq_jug_n for b in b2b_set) if eq_jug_n else False
        es_visita = _norm(visitante) in eq_jug_n or eq_jug_n in _norm(visitante)
        factor_b2b = (0.94 if es_visita else 0.96) if es_b2b else 1.0

        recientes = df_j[col_stat].astype(float).tolist()
        mediana_raw = float(np.median(recientes))
        std = float(np.std(recientes))

        factor_total = factor_rival * factor_ritmo * factor_uso * factor_b2b
        proy_adj = proy_base_min * factor_total
        mediana_adj = mediana_raw * (min_esp / max(min_prom, 1.0)) * factor_total

        defensa_elite = def_rival <= (media_liga - 2.5)
        defensa_muro = def_rival <= (media_liga - 4.0)
        tag_info = f"{min_prom:.0f}→{min_esp:.0f} min · Def rival {def_rival:.1f}"

        # --- EVALUAR OVER ---
        bloquear_rol_muro = defensa_muro and es_jugador_rol and col_stat in ("PTS", "PRA")
        if (
            prop["over_odds"]
            and 1.10 <= prop["over_odds"] <= MAX_MOMIO_SEGURO
            and not riesgo_descanso_estrella
            and not bloquear_rol_muro
            and spread_abs < 12.5
        ):
            hits_over = sum(1 for x in recientes if x > linea)
            hit_rate = hits_over / len(recientes)

            if factor_uso > 1.0 and not es_b2b:
                cumple_over = hit_rate >= 0.65 and proy_adj >= linea + margen_min and std <= std_max
            elif es_b2b or defensa_elite:
                cumple_over = hit_rate >= 0.85 and proy_adj >= linea + (margen_min * 1.4) and mediana_adj > linea and std <= std_max
            else:
                cumple_over = hit_rate >= 0.75 and proy_adj >= linea + margen_min and mediana_adj > linea and std <= std_max

            if cumple_over:
                margen_rel = (proy_adj - linea) / max(abs(linea), 1.0)
                prob_margen = min(0.85, 0.56 + (margen_rel * 0.75))
                prob_est = (hit_rate * 0.60) + (prob_margen * 0.40)
                if defensa_elite:
                    prob_est -= 0.05
                prob_est = float(np.clip(prob_est, 0.55, 0.83))
                ev = (prob_est * prop["over_odds"]) - 1.0

                if prob_est >= 0.72:
                    bonus = 2.0 if col_stat in ("REB", "AST", "PRA") else 0.0
                    notas = []
                    if factor_uso > 1.0:
                        bonus += 6.0
                        notas.append(f"🔥 Uso extra (Sin {', '.join(estrellas_out[:2])})")
                    if nota_mem_prop:
                        notas.append(nota_mem_prop)
                    extra_txt = (" · " + " · ".join(notas)) if notas else ""
                    candidatos.append({
                        "tipo": f"Player Prop NBA ({unidad} Over)",
                        "jugador": jug,
                        "mercado": col_stat,
                        "lado": "OVER",
                        "linea": linea,
                        "texto": f"{jug} Más de {linea} {unidad} @ {prop['over_odds']:.2f}",
                        "detalle": f"Patrón {hits_over}/{len(recientes)} · Proy {proy_adj:.1f} ({tag_info}){extra_txt}",
                        "prob": prob_est,
                        "ev": ev,
                        "momio": prop["over_odds"],
                        "score": round((prob_est * 100) + (hit_rate * 8) + bonus + ajuste_score_mem, 1),
                    })

        # --- EVALUAR UNDER ---
        if prop["under_odds"] and 1.10 <= prop["under_odds"] <= MAX_MOMIO_SEGURO and factor_uso == 1.0:
            hits_under = sum(1 for x in recientes if x < linea)
            hit_rate = hits_under / len(recientes)

            if es_superestrella and col_stat in ("PTS", "PRA"):
                cumple_under = (
                    hit_rate >= 0.80
                    and proy_adj <= linea - (margen_min * 1.5)
                    and mediana_adj < linea
                    and std <= std_max
                )
            elif riesgo_descanso_estrella:
                cumple_under = hit_rate >= 0.70 and proy_adj <= linea - margen_min and std <= std_max
            elif es_b2b:
                cumple_under = hit_rate >= 0.75 and proy_adj <= linea - margen_min and std <= std_max
            else:
                cumple_under = hit_rate >= 0.75 and proy_adj <= linea - margen_min and mediana_adj < linea and std <= std_max

            if cumple_under:
                margen_rel = (linea - proy_adj) / max(abs(linea), 1.0)
                prob_margen = min(0.85, 0.56 + (margen_rel * 0.75))
                prob_est = (hit_rate * 0.60) + (prob_margen * 0.40)
                prob_est = float(np.clip(prob_est, 0.55, 0.83))
                ev = (prob_est * prop["under_odds"]) - 1.0

                if prob_est >= 0.72:
                    bonus = 2.0 if col_stat in ("REB", "AST", "PRA") else 0.0
                    notas = []
                    if riesgo_descanso_estrella:
                        notas.append(f"⚠️ Descanso (Fav {spread_equipo:+.1f} + juego mañana/dependencia)")
                    if es_b2b:
                        bonus += 4.0
                        notas.append("🔋 Fatiga Back-to-Back")
                    if nota_mem_prop:
                        notas.append(nota_mem_prop)
                    extra_txt = (" · " + " · ".join(notas)) if notas else ""
                    candidatos.append({
                        "tipo": f"Player Prop NBA ({unidad} Under)",
                        "jugador": jug,
                        "mercado": col_stat,
                        "lado": "UNDER",
                        "linea": linea,
                        "texto": f"{jug} Menos de {linea} {unidad} @ {prop['under_odds']:.2f}",
                        "detalle": f"Patrón {hits_under}/{len(recientes)} · Proy {proy_adj:.1f} ({tag_info}){extra_txt}",
                        "prob": prob_est,
                        "ev": ev,
                        "momio": prop["under_odds"],
                        "score": round((prob_est * 100) + (hit_rate * 8) + bonus + ajuste_score_mem, 1),
                    })

    candidatos.sort(key=lambda x: x["score"], reverse=True)
    return candidatos


# ==============================================================================
# MOTOR DE PATRONES NFL (DvP + ESPECIALIDAD + TRIMMED MEAN + MAX MOMIO 1.80)
# ==============================================================================
def evaluar_patrones_props_nfl(
    props_lista,
    df_jugadores,
    es_techado=False,
    viento_mph=0.0,
    lluvia_mm=0.0,
    nieve_cm=0.0,
    jugadores_fuera=None,
    local="",
    visitante="",
    def_loc=22.0,
    def_vis=22.0,
    media_liga=22.0,
    spread_abs=0.0,
    spread_local=0.0,
):
    if not props_lista or df_jugadores is None or df_jugadores.empty:
        return []

    fuera_set = {_norm(j) for j in (jugadores_fuera or set())}
    hay_lluvia = (not es_techado) and lluvia_mm >= 1.0
    hay_nieve = (not es_techado) and nieve_cm >= 0.5
    mal_clima = (not es_techado) and (viento_mph >= 15.0 or hay_lluvia or hay_nieve)
    duelo_parejo = spread_abs <= 4.5

    clima_tags = []
    if viento_mph >= 15.0 and not es_techado:
        clima_tags.append(f"viento {viento_mph:.0f} mph")
    if hay_lluvia:
        clima_tags.append(f"lluvia {lluvia_mm:.1f} mm")
    if hay_nieve:
        clima_tags.append(f"nieve {nieve_cm:.1f} cm")
    etiqueta_clima = " + ".join(clima_tags)

    rb1_yds_por_equipo = {}
    df_rush_all = df_jugadores[df_jugadores["Categoria"] == "rushing"]
    if not df_rush_all.empty:
        for eq_g, grp_eq in df_rush_all.groupby("Equipo"):
            grp_activos = grp_eq[~grp_eq["Jugador"].apply(lambda x: _norm(str(x)) in fuera_set)]
            if not grp_activos.empty:
                top_rb_yds = grp_activos.groupby("Jugador")["Yardas"].mean().max()
                rb1_yds_por_equipo[_norm(str(eq_g))] = float(top_rb_yds)

    bajas_volumen_nfl = {}
    for (eq_g, cat_g, jug_g), grp in df_jugadores.groupby(["Equipo", "Categoria", "Jugador"]):
        if _norm(str(jug_g)) not in fuera_set:
            continue
        if cat_g == "receiving" and grp["Targets"].mean() >= 6.5:
            bajas_volumen_nfl.setdefault((_norm(str(eq_g)), "receiving"), []).append(str(jug_g))
        elif cat_g == "rushing" and grp["Acarreos"].mean() >= 14.0:
            bajas_volumen_nfl.setdefault((_norm(str(eq_g)), "rushing"), []).append(str(jug_g))

    candidatos = []
    mapa_mercado = {
        "player_pass_yds": ("passing", "Yardas", "yds pase"),
        "player_rush_yds": ("rushing", "Yardas", "yds tierra"),
        "player_reception_yds": ("receiving", "Yardas", "yds rec"),
        "player_receptions": ("receiving", "Recepciones", "recepciones"),
        "player_rush_attempts": ("rushing", "Acarreos", "acarreos"),
        "player_field_goals": ("kicking", "FG_Anotados", "FG anotados"),
    }

    for prop in props_lista:
        mercado = prop["mercado"]
        if mercado == "player_anytime_td" or mercado not in mapa_mercado:
            continue

        jug = prop["jugador"]
        jug_n = _norm(jug)
        if jug_n in fuera_set:
            continue

        if mal_clima and mercado == "player_field_goals":
            continue

        df_j_raw = df_jugadores[df_jugadores["Jugador"].apply(lambda x: _norm(str(x)) == jug_n)]
        if df_j_raw.empty:
            continue

        equipo_jug = str(df_j_raw.iloc[0].get("Equipo", ""))
        eq_jug_n = _norm(equipo_jug)
        if (local or visitante) and not _pertenece_al_partido(equipo_jug, local, visitante):
            continue
        df_j = df_j_raw[df_j_raw["Equipo"].apply(lambda x: _norm(str(x)) == eq_jug_n)]
        if df_j.empty:
            continue

        cat, col_stat, unidad = mapa_mercado[mercado]
        if col_stat not in df_j.columns:
            continue

        especialidad = _detectar_especialidad_nfl(df_j)
        if especialidad is None or cat != especialidad:
            continue

        def_rival = _obtener_def_rival(equipo_jug, local, visitante, def_loc, def_vis, media_liga)
        factor_pts = float(np.clip(def_rival / max(media_liga, 14.0), 0.72, 1.18))
        rival_nombre = _obtener_nombre_rival(equipo_jug, local, visitante)
        factor_dvp, prom_dvp = _calcular_factor_dvp_nfl(df_jugadores, rival_nombre, cat, col_stat)

        if factor_dvp is not None:
            factor_rival = float(np.clip(0.65 * factor_dvp + 0.35 * factor_pts, 0.72, 1.20))
            defensa_elite = (factor_dvp <= 0.86) or (def_rival <= media_liga - 2.5)
            tag_rival = f"DvP {prom_dvp:.0f} {unidad}/j · Def {def_rival:.1f} pts/j"
        else:
            factor_rival = factor_pts
            defensa_elite = def_rival <= (media_liga - 2.5)
            tag_rival = f"Def rival {def_rival:.1f} pts/j"

        es_loc = _es_equipo_local(equipo_jug, local)
        spread_equipo = spread_local if es_loc else -spread_local
        fav_paliza_nfl = spread_equipo <= -9.5
        es_underdog = spread_equipo >= 3.0

        rb1_yds = rb1_yds_por_equipo.get(eq_jug_n, 60.0)
        ataque_terrestre_debil = rb1_yds < 50.0

        viene_de_domo = False
        if "Es_Techado" in df_j.columns:
            viene_de_domo = bool(df_j["Es_Techado"].head(5).mean() >= 0.6)
        else:
            viene_de_domo = any(t in eq_jug_n for t in ESTADIOS_TECHADOS_NFL)
        transicion_domo_exterior = viene_de_domo and (not es_techado) and mal_clima

        df_cat = df_j[df_j["Categoria"] == cat].head(6)
        if len(df_cat) < 4:
            continue

        if cat == "receiving" and df_cat["Targets"].mean() < 5.5:
            continue
        if cat == "rushing" and df_cat["Acarreos"].mean() < 10.0:
            continue
        if cat == "kicking" and "FG_Intentados" in df_cat.columns and df_cat["FG_Intentados"].mean() < 1.5:
            continue

        valores = df_cat[col_stat].astype(float).tolist()
        linea = prop["linea"]
        prom_robusto = _proyeccion_robusta(valores)
        mediana_raw = float(np.median(valores))

        titulares_out = bajas_volumen_nfl.get((eq_jug_n, cat), [])
        factor_uso = 1.12 if titulares_out else 1.0

        riesgo_descanso_aereo = fav_paliza_nfl and cat in ("passing", "receiving")
        if riesgo_descanso_aereo:
            factor_guion = 0.88
        elif fav_paliza_nfl and cat == "rushing":
            factor_guion = 1.08
        elif es_underdog and cat == "rushing":
            factor_guion = 0.91
        else:
            factor_guion = 1.0

        factor_clima = 1.0
        if mal_clima:
            if mercado in ("player_pass_yds", "player_reception_yds"):
                factor_clima = 0.90 if ataque_terrestre_debil else 0.84
            elif mercado == "player_receptions":
                factor_clima = 0.96 if ataque_terrestre_debil else 0.88
            elif cat == "rushing":
                factor_clima = 1.00 if defensa_elite else 1.06

        if transicion_domo_exterior:
            factor_clima *= 0.95

        mult_ef = (1.05 if (cat == "kicking" and defensa_elite) else factor_rival) * factor_uso * factor_guion * factor_clima
        prom_adj = prom_robusto * mult_ef
        mediana_adj = mediana_raw * mult_ef

        # --- EVALUAR OVER ---
        bloquear_over_clima = mal_clima and mercado in ("player_pass_yds", "player_reception_yds", "player_receptions")
        if prop["over_odds"] and 1.10 <= prop["over_odds"] <= MAX_MOMIO_SEGURO and not riesgo_descanso_aereo and not bloquear_over_clima:
            hits_over = sum(1 for v in valores if v > linea)
            hit_rate = hits_over / len(valores)
            req_hit = 0.65 if (titulares_out or (mal_clima and cat == "rushing" and not defensa_elite)) else 0.75
            if hit_rate >= req_hit and prom_adj > linea and mediana_adj >= linea:
                margen_rel = (prom_adj - linea) / max(abs(linea), 1.0)
                prob_margen = min(0.86, 0.56 + (margen_rel * 0.75))
                prob_est = (hit_rate * 0.60) + (prob_margen * 0.40)

                if defensa_elite and cat != "kicking":
                    prob_est -= 0.06
                if es_underdog and cat == "rushing":
                    prob_est -= 0.04
                if transicion_domo_exterior:
                    prob_est -= 0.03

                prob_est = float(np.clip(prob_est, 0.55, 0.82))
                ev = (prob_est * prop["over_odds"]) - 1.0

                if prob_est >= 0.68:
                    notas = []
                    if titulares_out:
                        notas.append(f"🔥 Volumen extra (Sin {titulares_out[0]})")
                    if mal_clima and cat == "rushing" and not defensa_elite:
                        notas.append(f"🌧️ Prioridad tierra ({etiqueta_clima})")
                    if defensa_elite and cat != "kicking":
                        notas.append("⚠️ Def élite")
                    if transicion_domo_exterior:
                        notas.append("⚠️ Domo→Exterior")
                    if es_underdog and cat == "rushing":
                        notas.append(f"⚠️ Underdog ({spread_equipo:+.1f})")
                    extra = (" · " + " · ".join(notas)) if notas else ""
                    candidatos.append({
                        "tipo": f"Player Prop NFL ({unidad})",
                        "jugador": jug,
                        "categoria": cat,
                        "mercado": col_stat,
                        "lado": "OVER",
                        "linea": linea,
                        "texto": f"{jug} Más de {linea} {unidad} @ {prop['over_odds']:.2f}",
                        "detalle": f"Patrón {hits_over}/{len(valores)} · Proy ajustada {prom_adj:.1f} ({tag_rival}){extra}",
                        "prob": prob_est,
                        "ev": ev,
                        "momio": prop["over_odds"],
                        "score": (prob_est * 100) + (margen_rel * 15),
                    })

        # --- EVALUAR UNDER ---
        evitar_under_checkdowns = mal_clima and mercado == "player_receptions" and ataque_terrestre_debil
        if prop["under_odds"] and 1.10 <= prop["under_odds"] <= MAX_MOMIO_SEGURO and not titulares_out and not evitar_under_checkdowns:
            hits_under = sum(1 for v in valores if v < linea)
            hit_rate = hits_under / len(valores)
            es_under_clima_aereo = mal_clima and mercado in ("player_pass_yds", "player_reception_yds")

            if es_under_clima_aereo or riesgo_descanso_aereo:
                req_hit = 0.50
            elif defensa_elite and duelo_parejo and cat in ("passing", "receiving"):
                req_hit = 0.65
            else:
                req_hit = 0.75

            if hit_rate >= req_hit and prom_adj < linea:
                margen_rel = (linea - prom_adj) / max(abs(linea), 1.0)
                prob_margen = min(0.86, 0.56 + (margen_rel * 0.75))
                prob_est = (hit_rate * 0.55) + (prob_margen * 0.45)

                if es_under_clima_aereo:
                    prob_est += 0.05 if not ataque_terrestre_debil else 0.02
                if riesgo_descanso_aereo:
                    prob_est += 0.04
                if defensa_elite:
                    prob_est += 0.03

                prob_est = float(np.clip(prob_est, 0.55, 0.82))
                ev = (prob_est * prop["under_odds"]) - 1.0

                if prob_est >= 0.68:
                    notas = []
                    if es_under_clima_aereo:
                        nota_rb = " (ojo: tierra débil, solo pases cortos)" if ataque_terrestre_debil else ""
                        notas.append(f"🌧️ Under clima ({etiqueta_clima}){nota_rb}")
                    if riesgo_descanso_aereo:
                        notas.append(f"⚠️ Sospecha descanso aéreo (Fav {spread_equipo:+.1f})")
                    extra = (" · " + " · ".join(notas)) if notas else ""
                    candidatos.append({
                        "tipo": f"Player Prop NFL ({unidad})",
                        "jugador": jug,
                        "categoria": cat,
                        "mercado": col_stat,
                        "lado": "UNDER",
                        "linea": linea,
                        "texto": f"{jug} Menos de {linea} {unidad} @ {prop['under_odds']:.2f}",
                        "detalle": f"Patrón {hits_under}/{len(valores)} · Proy ajustada {prom_adj:.1f} ({tag_rival}){extra}",
                        "prob": prob_est,
                        "ev": ev,
                        "momio": prop["under_odds"],
                        "score": (prob_est * 100) + (margen_rel * 15),
                    })

    candidatos.sort(key=lambda x: x["score"], reverse=True)
    return candidatos


# ==============================================================================
# 3. AUDITORÍA AUTOMÁTICA DE PLAYER PROPS (historial_props.csv)
# ==============================================================================
def registrar_props_auditoria(props_lista, liga, fecha, local, visitante, max_guardar=3):
    """Guarda los mejores props recomendados del día para auditarlos al día siguiente."""
    if not props_lista:
        return

    filas = []
    for pr in props_lista[:max_guardar]:
        if not pr.get("jugador") or not pr.get("mercado"):
            continue
        filas.append({
            "Fecha": str(fecha),
            "Liga": liga.upper(),
            "Partido": f"{local} vs {visitante}",
            "Jugador": pr["jugador"],
            "Categoria": pr.get("categoria", ""),
            "Mercado": pr["mercado"],
            "Lado": pr.get("lado", "OVER"),
            "Linea": float(pr.get("linea", 0.0)),
            "Momio": float(pr.get("momio", 1.0)),
            "Prob_Est": round(float(pr.get("prob", 0.0)) * 100.0, 1),
            "Resultado_Real": np.nan,
            "Acierto": np.nan,
        })

    if not filas:
        return

    df_new = pd.DataFrame(filas)
    if os.path.exists(ARCHIVO_AUDITORIA_PROPS):
        try:
            df_old = pd.read_csv(ARCHIVO_AUDITORIA_PROPS, encoding="utf-8-sig")
            df_all = pd.concat([df_old, df_new], ignore_index=True)
            df_all = df_all.drop_duplicates(
                subset=["Fecha", "Liga", "Jugador", "Mercado", "Lado"], keep="first"
            )
            df_all.to_csv(ARCHIVO_AUDITORIA_PROPS, index=False, encoding="utf-8-sig")
            return
        except Exception:
            pass
    df_new.to_csv(ARCHIVO_AUDITORIA_PROPS, index=False, encoding="utf-8-sig")


def auditar_props_historicos(
    archivo_nba="jugadores_nba_stats.csv",
    archivo_nfl="jugadores_nfl_stats.csv",
):
    """Califica automáticamente los props guardados en historial_props.csv usando los boxscores reales."""
    if not os.path.exists(ARCHIVO_AUDITORIA_PROPS):
        return

    try:
        df_aud = pd.read_csv(ARCHIVO_AUDITORIA_PROPS, encoding="utf-8-sig")
        if df_aud.empty:
            return

        df_nba = pd.read_csv(archivo_nba, encoding="utf-8-sig") if os.path.exists(archivo_nba) else pd.DataFrame()
        df_nfl = pd.read_csv(archivo_nfl, encoding="utf-8-sig") if os.path.exists(archivo_nfl) else pd.DataFrame()

        actualizados = 0
        for idx, row in df_aud.iterrows():
            if pd.notna(row.get("Acierto")):
                continue

            liga = str(row.get("Liga", "")).upper()
            fecha = str(row.get("Fecha", ""))
            jug_n = _norm(str(row.get("Jugador", "")))
            mercado = str(row.get("Mercado", ""))
            lado = str(row.get("Lado", "OVER")).upper()
            linea = float(row.get("Linea", 0.0))

            df_src = df_nba if liga == "NBA" else df_nfl
            if df_src.empty or "Fecha" not in df_src.columns or mercado not in df_src.columns:
                continue

            mask = (df_src["Fecha"].astype(str) == fecha) & (
                df_src["Jugador"].apply(lambda x: _norm(str(x)) == jug_n)
            )
            if liga == "NFL" and pd.notna(row.get("Categoria")) and str(row.get("Categoria")).strip():
                mask = mask & (df_src["Categoria"].astype(str) == str(row.get("Categoria")))

            match = df_src[mask]
            if match.empty:
                continue

            val_real = float(match.iloc[0][mercado])
            acierto = (val_real > linea) if lado == "OVER" else (val_real < linea)
            df_aud.at[idx, "Resultado_Real"] = val_real
            df_aud.at[idx, "Acierto"] = bool(acierto)
            actualizados += 1

        if actualizados > 0:
            df_aud.to_csv(ARCHIVO_AUDITORIA_PROPS, index=False, encoding="utf-8-sig")
            eval_df = df_aud[df_aud["Acierto"].notna()]
            tasa = eval_df["Acierto"].astype(bool).mean() * 100.0
            logging.info(f"📈 Auditoría Props actualizada: {actualizados} calificados | Acierto global: {tasa:.1f}% ({len(eval_df)} props).")
    except Exception as e:
        logging.warning(f"⚠️ Error auditando historial_props.csv: {e}")


# ==============================================================================
# 4. FILTRO DE CORRELACIÓN PARA PARLAYS (EVITA PICKS CONTRADICTORIOS)
# ==============================================================================
def filtrar_correlacion_parlay(picks_lista):
    """
    Filtra una lista de picks candidatos para parlay evitando:
    - Repetir jugador.
    - Contradicciones en el mismo partido (ej. QB Under pase + WR Over recepciones, o Under total + Over puntos).
    """
    seleccionados = []
    jugadores_usados = set()
    estado_partido = {}

    for pk in picks_lista:
        partido = _norm(str(pk.get("partido", pk.get("Partido", ""))))
        texto_n = _norm(str(pk.get("texto", pk.get("Parley_Pick", ""))))
        tipo_n = _norm(str(pk.get("tipo", pk.get("Parley_Tipo", ""))))
        jug_n = _norm(str(pk.get("jugador", "")))

        if jug_n and jug_n in jugadores_usados:
            continue

        es_over = ("mas de" in texto_n) or ("altas" in texto_n) or ("over" in texto_n)
        es_under = ("menos de" in texto_n) or ("bajas" in texto_n) or ("under" in texto_n)
        es_pase = ("yds pase" in texto_n) or ("pase" in tipo_n)
        es_rec = ("yds rec" in texto_n) or ("recepciones" in texto_n)
        es_total_under = ("bajas" in texto_n) and ("totales" in tipo_n)
        es_pts_over = es_over and (("pts" in texto_n) or ("pra" in texto_n))

        prev = estado_partido.get(partido, set())
        contradiccion = False
        if partido:
            if es_pase and es_under and "rec_over" in prev:
                contradiccion = True
            if es_rec and es_over and "pase_under" in prev:
                contradiccion = True
            if es_pase and es_over and "rec_under" in prev:
                contradiccion = True
            if es_rec and es_under and "pase_over" in prev:
                contradiccion = True
            if es_total_under and "pts_over" in prev:
                contradiccion = True
            if es_pts_over and "total_under" in prev:
                contradiccion = True

        if contradiccion:
            continue

        seleccionados.append(pk)
        if jug_n:
            jugadores_usados.add(jug_n)
        if partido:
            tags = estado_partido.setdefault(partido, set())
            if es_pase and es_under:
                tags.add("pase_under")
            if es_pase and es_over:
                tags.add("pase_over")
            if es_rec and es_over:
                tags.add("rec_over")
            if es_rec and es_under:
                tags.add("rec_under")
            if es_total_under:
                tags.add("total_under")
            if es_pts_over:
                tags.add("pts_over")

    return seleccionados
