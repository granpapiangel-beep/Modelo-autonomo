import logging
import os
import unicodedata
import numpy as np
import pandas as pd
import requests

ODDS_API_BASE = "https://api.the-odds-api.com/v4/sports"
BOOKMAKERS_PREFERIDOS = ["pinnacle", "draftkings", "fanduel", "betmgm", "betrivers"]


def _norm(texto):
    if not isinstance(texto, str):
        return ""
    return "".join(
        c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn"
    ).lower().strip()


def _obtener_api_key():
    return os.environ.get("ODDS_API_KEY", "").strip()


def _seleccionar_bookmaker(bookmakers):
    if not bookmakers:
        return None
    por_clave = {b.get("key", "").lower(): b for b in bookmakers}
    for pref in BOOKMAKERS_PREFERIDOS:
        if pref in por_clave:
            return por_clave[pref]
    return bookmakers[0]


def obtener_lineas_principales(sport_key="basketball_nba"):
    """
    Descarga Moneyline (h2h), Spread y Totales en vivo desde The Odds API.
    Retorna un diccionario indexado por (home_norm, away_norm).
    """
    api_key = _obtener_api_key()
    if not api_key:
        logging.info("ℹ️ ODDS_API_KEY no configurada. Usando líneas de respaldo (ESPN).")
        return {}

    url = f"{ODDS_API_BASE}/{sport_key}/odds"
    params = {
        "apiKey": api_key,
        "regions": "us",
        "markets": "h2h,spreads,totals",
        "oddsFormat": "decimal",
    }

    try:
        resp = requests.get(url, params=params, timeout=15)
        if resp.status_code != 200:
            logging.warning(f"⚠️ The Odds API ({sport_key}) respondió HTTP {resp.status_code}.")
            return {}
        eventos = resp.json()
    except Exception as e:
        logging.warning(f"⚠️ Error consultando The Odds API ({sport_key}): {e}")
        return {}

    resultado = {}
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

        resultado[(_norm(home_raw), _norm(away_raw))] = info

    logging.info(f"✅ The Odds API ({sport_key}): {len(resultado)} partidos con líneas reales cargadas.")
    return resultado


def buscar_linea_partido(mapa_odds, local, visitante):
    """Busca un partido en el mapa de The Odds API por coincidencia parcial de nombre."""
    loc_n, vis_n = _norm(local), _norm(visitante)
    for (h_key, a_key), info in mapa_odds.items():
        if (loc_n in h_key or h_key in loc_n) and (vis_n in a_key or a_key in vis_n):
            return info
    return None


def obtener_player_props(sport_key, odds_event_id, mercados):
    """
    Descarga Player Props de un partido específico desde The Odds API.
    Retorna lista de props: {mercado, jugador, linea, over_odds, under_odds, bookmaker}.
    """
    api_key = _obtener_api_key()
    if not api_key or not odds_event_id:
        return []

    url = f"{ODDS_API_BASE}/{sport_key}/events/{odds_event_id}/odds"
    params = {
        "apiKey": api_key,
        "regions": "us",
        "markets": ",".join(mercados),
        "oddsFormat": "decimal",
    }

    try:
        resp = requests.get(url, params=params, timeout=12)
        if resp.status_code != 200:
            return []
        data = resp.json()
    except Exception:
        return []

    bm = _seleccionar_bookmaker(data.get("bookmakers", []))
    if not bm:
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

            # Para Anytime TD no hay 'point', la línea implícita es 0.5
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

    return list(props_agrupados.values())


# ==============================================================================
# MOTOR DE PATRONES: PLAYER PROPS NBA
# ==============================================================================
def evaluar_patrones_props_nba(props_lista, df_titulares, spread_abs=0.0, jugadores_fuera=None):
    """
    Evalúa Player Props de puntos NBA contra el historial real del jugador.
    Exige: >= 4 juegos recientes, Hit Rate >= 75%, baja varianza y sin riesgo extremo de blowout.
    """
    if not props_lista or df_titulares is None or df_titulares.empty:
        return []
    if spread_abs >= 12.5:
        return []  # Evitar props de jugadores en partidos con riesgo alto de paliza (blowout)

    fuera_set = {_norm(j) for j in (jugadores_fuera or set())}
    cols_fechas = [c for c in df_titulares.columns if c not in ("Equipo", "Posicion", "Jugador")]
    candidatos = []

    for prop in props_lista:
        if prop["mercado"] != "player_points":
            continue
        jug = prop["jugador"]
        jug_n = _norm(jug)
        if jug_n in fuera_set:
            continue

        fila = df_titulares[df_titulares["Jugador"].apply(lambda x: _norm(str(x)) == jug_n)]
        if fila.empty:
            continue

        row = fila.iloc[0]
        puntajes = []
        for col in cols_fechas:
            val = str(row.get(col, "")).lower().replace("pts", "").strip()
            try:
                if val and val != "nan":
                    puntajes.append(float(val))
            except ValueError:
                continue

        recientes = puntajes[-8:]
        if len(recientes) < 4:
            continue

        linea = prop["linea"]
        prom = float(np.mean(recientes))
        std = float(np.std(recientes))
        mediana = float(np.median(recientes))

        # Evaluar OVER
        if prop["over_odds"] and 1.45 <= prop["over_odds"] <= 2.20:
            hits_over = sum(1 for x in recientes if x > linea)
            hit_rate = hits_over / len(recientes)
            if hit_rate >= 0.75 and mediana > linea and prom >= linea + 1.5 and std <= 7.5:
                prob_est = min(0.82, hit_rate * 0.92)
                ev = (prob_est * prop["over_odds"]) - 1.0
                if ev >= 0.03:
                    candidatos.append({
                        "tipo": "Player Prop NBA (Over)",
                        "texto": f"{jug} Más de {linea} pts @ {prop['over_odds']:.2f}",
                        "detalle": f"Patrón {hits_over}/{len(recientes)} ({hit_rate*100:.0f}%) · Prom {prom:.1f} · Mediana {mediana:.1f} · Std {std:.1f}",
                        "prob": prob_est,
                        "ev": ev,
                        "momio": prop["over_odds"],
                        "score": (prob_est * 100) + (ev * 80) + (hit_rate * 15),
                    })

        # Evaluar UNDER
        if prop["under_odds"] and 1.45 <= prop["under_odds"] <= 2.20:
            hits_under = sum(1 for x in recientes if x < linea)
            hit_rate = hits_under / len(recientes)
            if hit_rate >= 0.75 and mediana < linea and prom <= linea - 1.5 and std <= 7.5:
                prob_est = min(0.82, hit_rate * 0.92)
                ev = (prob_est * prop["under_odds"]) - 1.0
                if ev >= 0.03:
                    candidatos.append({
                        "tipo": "Player Prop NBA (Under)",
                        "texto": f"{jug} Menos de {linea} pts @ {prop['under_odds']:.2f}",
                        "detalle": f"Patrón {hits_under}/{len(recientes)} ({hit_rate*100:.0f}%) · Prom {prom:.1f} · Mediana {mediana:.1f} · Std {std:.1f}",
                        "prob": prob_est,
                        "ev": ev,
                        "momio": prop["under_odds"],
                        "score": (prob_est * 100) + (ev * 80) + (hit_rate * 15),
                    })

    candidatos.sort(key=lambda x: x["score"], reverse=True)
    return candidatos


# ==============================================================================
# MOTOR DE PATRONES: PLAYER PROPS NFL (YARDAS, TD Y GOLES DE CAMPO)
# ==============================================================================
def evaluar_patrones_props_nfl(
    props_lista,
    df_jugadores,
    es_techado=False,
    viento_mph=0.0,
    jugadores_fuera=None,
):
    """
    Evalúa Player Props NFL (pase, tierra, recepción, Anytime TD y Goles de Campo)
    usando consistencia real (Hit Rate >= 75%) + volumen + filtro climático.
    """
    if not props_lista or df_jugadores is None or df_jugadores.empty:
        return []

    fuera_set = {_norm(j) for j in (jugadores_fuera or set())}
    mal_clima = (not es_techado) and viento_mph >= 15.0
    candidatos = []

    mapa_mercado = {
        "player_pass_yds": ("passing", "Yardas", "yds pase"),
        "player_rush_yds": ("rushing", "Yardas", "yds tierra"),
        "player_reception_yds": ("receiving", "Yardas", "yds rec"),
        "player_field_goals": ("kicking", "FG_Anotados", "FG anotados"),
    }

    for prop in props_lista:
        mercado = prop["mercado"]
        jug = prop["jugador"]
        jug_n = _norm(jug)
        if jug_n in fuera_set:
            continue

        # Bloqueo climático: en viento fuerte no apostar Overs aéreos ni de pateadores
        if mal_clima and mercado in ("player_pass_yds", "player_reception_yds", "player_field_goals"):
            continue

        df_j = df_jugadores[df_jugadores["Jugador"].apply(lambda x: _norm(str(x)) == jug_n)]
        if df_j.empty:
            continue

        # Caso 1: Anytime TD
        if mercado == "player_anytime_td" and prop["over_odds"] and 1.50 <= prop["over_odds"] <= 2.60:
            td_por_juego = df_j.groupby("Event_ID")["TD"].sum().tail(6).tolist()
            if len(td_por_juego) < 4:
                continue
            hits = sum(1 for t in td_por_juego if t >= 1)
            hit_rate = hits / len(td_por_juego)
            if hit_rate >= 0.75:
                prob_est = min(0.78, hit_rate * 0.90)
                ev = (prob_est * prop["over_odds"]) - 1.0
                if ev >= 0.04:
                    candidatos.append({
                        "tipo": "Player Prop NFL (Anytime TD)",
                        "texto": f"{jug} Anota TD @ {prop['over_odds']:.2f}",
                        "detalle": f"Patrón TD en {hits}/{len(td_por_juego)} juegos ({hit_rate*100:.0f}%)",
                        "prob": prob_est,
                        "ev": ev,
                        "momio": prop["over_odds"],
                        "score": (prob_est * 100) + (ev * 80) + (hit_rate * 15),
                    })
            continue

        # Caso 2: Yardas o Goles de Campo
        if mercado not in mapa_mercado:
            continue

        cat, col_stat, unidad = mapa_mercado[mercado]
        if col_stat not in df_j.columns:
            continue

        df_cat = df_j[df_j["Categoria"] == cat].head(6)
        if len(df_cat) < 4:
            continue

        # Filtros de volumen mínimo garantizado
        if cat == "receiving" and df_cat["Targets"].mean() < 5.0:
            continue
        if cat == "rushing" and df_cat["Acarreos"].mean() < 11.0:
            continue
        if cat == "kicking" and "FG_Intentados" in df_cat.columns and df_cat["FG_Intentados"].mean() < 1.5:
            continue

        valores = df_cat[col_stat].astype(float).tolist()
        linea = prop["linea"]
        prom = float(np.mean(valores))
        mediana = float(np.median(valores))

        if prop["over_odds"] and 1.45 <= prop["over_odds"] <= 2.25:
            hits_over = sum(1 for v in valores if v > linea)
            hit_rate = hits_over / len(valores)
            if hit_rate >= 0.75 and mediana > linea:
                prob_est = min(0.80, hit_rate * 0.92)
                ev = (prob_est * prop["over_odds"]) - 1.0
                if ev >= 0.03:
                    candidatos.append({
                        "tipo": f"Player Prop NFL ({unidad})",
                        "texto": f"{jug} Más de {linea} {unidad} @ {prop['over_odds']:.2f}",
                        "detalle": f"Patrón {hits_over}/{len(valores)} ({hit_rate*100:.0f}%) · Prom {prom:.1f} · Mediana {mediana:.1f}",
                        "prob": prob_est,
                        "ev": ev,
                        "momio": prop["over_odds"],
                        "score": (prob_est * 100) + (ev * 80) + (hit_rate * 15),
                    })

        if prop["under_odds"] and 1.45 <= prop["under_odds"] <= 2.25:
            hits_under = sum(1 for v in valores if v < linea)
            hit_rate = hits_under / len(valores)
            if hit_rate >= 0.75 and mediana < linea:
                prob_est = min(0.80, hit_rate * 0.92)
                ev = (prob_est * prop["under_odds"]) - 1.0
                if ev >= 0.03:
                    candidatos.append({
                        "tipo": f"Player Prop NFL ({unidad})",
                        "texto": f"{jug} Menos de {linea} {unidad} @ {prop['under_odds']:.2f}",
                        "detalle": f"Patrón {hits_under}/{len(valores)} ({hit_rate*100:.0f}%) · Prom {prom:.1f} · Mediana {mediana:.1f}",
                        "prob": prob_est,
                        "ev": ev,
                        "momio": prop["under_odds"],
                        "score": (prob_est * 100) + (ev * 80) + (hit_rate * 15),
                    })

    candidatos.sort(key=lambda x: x["score"], reverse=True)
    return candidatos
