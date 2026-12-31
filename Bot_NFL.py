from datetime import datetime, timezone, timedelta
import json
import logging
import os
import re
import unicodedata
import numpy as np
import pandas as pd
import requests
from scipy.stats import norm

from context_factors_nfl import evaluar_factores_contextuales_nfl
from sync_jugadores_nfl import sincronizar_jugadores_nfl, ARCHIVO_JUGADORES_NFL
from memoria_equipos_nfl import (
    sincronizar_memoria_nfl,
    obtener_ajuste_memoria_partido_nfl,
)
from odds_api import (
    obtener_lineas_principales,
    buscar_linea_partido,
    obtener_player_props,
    evaluar_patrones_props_nfl,
    registrar_props_auditoria,
    auditar_props_historicos,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

ARCHIVO_HISTORIAL = "historial_evaluaciones_nfl.csv"
ARCHIVO_LESIONES = "alertas_lesiones_nfl.json"
ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"
ESPN_STANDINGS_URL = "https://site.api.espn.com/apis/v2/sports/football/nfl/standings"

TIERS_BASE_EQUIPOS = {
    "Ravens": 22.0, "49ers": 22.0, "Lions": 22.0, "Bills": 22.0, "Dolphins": 22.0,
    "Cowboys": 22.0, "Eagles": 22.0, "Chiefs": 22.0, "Rams": 22.0, "Texans": 22.0,
    "Packers": 22.0, "Bengals": 22.0, "Browns": 22.0, "Saints": 22.0, "Bears": 22.0,
    "Colts": 22.0, "Jaguars": 22.0, "Buccaneers": 22.0, "Seahawks": 22.0, "Falcons": 22.0,
    "Chargers": 22.0, "Vikings": 22.0, "Raiders": 22.0, "Broncos": 22.0, "Cardinals": 22.0,
    "Commanders": 22.0, "Steelers": 22.0, "Titans": 22.0, "Giants": 22.0, "Jets": 22.0,
    "Patriots": 22.0, "Panthers": 22.0
}

ESTADIOS_TECHADOS = {
    "Falcons", "Saints", "Vikings", "Lions", "Cowboys",
    "Texans", "Colts", "Cardinals", "Rams", "Chargers", "Raiders"
}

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
    return "".join(
        c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn"
    ).lower().strip()


def pedido_espn(url, timeout=10, max_retries=3):
    for _ in range(max_retries):
        try:
            resp = requests.get(url, timeout=timeout)
            if resp.status_code == 200:
                return resp
        except Exception:
            pass
    return None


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
# 1. ESTADÍSTICAS REALES + RÉCORD W-L (DETECCIÓN DE ELIMINADOS / DRAFT 2027)
# ==============================================================================
def obtener_standings_temporada_nfl():
    resp = pedido_espn(ESPN_STANDINGS_URL, timeout=10, max_retries=3)
    if not resp:
        return {}

    temporada = {}
    mes_actual = datetime.now(timezone(timedelta(hours=-6))).month
    recta_final = mes_actual in (12, 1)

    try:
        data = resp.json()
        for conf in data.get("children", []):
            entries = conf.get("standings", {}).get("entries", [])
            for entry in entries:
                nombre = entry.get("team", {}).get("name", "")
                if not nombre:
                    continue
                stats_map = {
                    s.get("name"): float(s.get("value", 0.0))
                    for s in entry.get("stats", [])
                    if s.get("value") is not None
                }
                wins = int(stats_map.get("wins", 0))
                losses = int(stats_map.get("losses", 0))
                ties = int(stats_map.get("ties", 0))
                juegos = max(stats_map.get("gamesPlayed", 0.0), float(wins + losses + ties))

                ppg = stats_map.get("avgPointsFor")
                papg = stats_map.get("avgPointsAgainst")
                if ppg is None and juegos > 0 and "pointsFor" in stats_map:
                    ppg = stats_map["pointsFor"] / juegos
                if papg is None and juegos > 0 and "pointsAgainst" in stats_map:
                    papg = stats_map["pointsAgainst"] / juegos

                win_pct = (wins + 0.5 * ties) / max(juegos, 1.0)
                eliminado = bool(recta_final and juegos >= 12 and (losses >= 9 or win_pct < 0.36))

                if ppg and papg and ppg > 0 and papg > 0:
                    temporada[nombre] = {
                        "off": float(ppg),
                        "def": float(papg),
                        "wins": wins,
                        "losses": losses,
                        "record": f"{wins}-{losses}" + (f"-{ties}" if ties else ""),
                        "eliminado": eliminado,
                    }
    except Exception as e:
        logging.warning(f"No se pudieron leer standings NFL de temporada: {e}")

    logging.info(f"🏆 Standings de temporada y récords cargados para {len(temporada)} equipos NFL.")
    return temporada


def obtener_stats_reales_equipos_nfl(dias_atras=35):
    logging.info("📐 Calculando peso real NFL (60% últimas 5 semanas + 40% temporada completa)...")
    tz_mexico = timezone(timedelta(hours=-6))
    hoy = datetime.now(tz_mexico).date()

    stats_temporada = obtener_standings_temporada_nfl()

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

    todos_equipos = set(historial.keys()) | set(stats_temporada.keys())
    stats_reales = {}
    for eq in todos_equipos:
        rec = historial.get(eq, {})
        temp = stats_temporada.get(eq)
        meta = {
            "record": temp["record"] if temp else "N/D",
            "eliminado": temp["eliminado"] if temp else False,
        }

        if rec.get("anotados") and temp:
            rec_off = float(np.mean(rec["anotados"][:5]))
            rec_def = float(np.mean(rec["recibidos"][:5]))
            stats_reales[eq] = {
                "off": round(0.60 * rec_off + 0.40 * temp["off"], 2),
                "def": round(0.60 * rec_def + 0.40 * temp["def"], 2),
                **meta,
            }
        elif rec.get("anotados"):
            stats_reales[eq] = {
                "off": float(np.mean(rec["anotados"][:5])),
                "def": float(np.mean(rec["recibidos"][:5])),
                **meta,
            }
        elif temp:
            stats_reales[eq] = temp

    logging.info(f"📊 Estadísticas reales combinadas cargadas para {len(stats_reales)} equipos NFL.")
    return stats_reales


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
        "ventaja_local": 1.8,
        "std_margen": 13.0,
        "std_total": 10.5,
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
            memoria["std_total"] = float(np.clip(np.std(errores_total), 8.5, 14.0))
        if len(errores_margen) >= 5:
            memoria["ventaja_local"] = float(np.clip(np.mean(errores_margen), 1.0, 3.0))
            memoria["std_margen"] = float(np.clip(np.std(errores_margen), 10.5, 15.5))

        for eq, errs in errores_por_equipo.items():
            if len(errs) >= 2:
                memoria["sesgo_equipos"][eq] = float(np.clip(np.mean(errs) * 0.25, -3.5, 3.5))

        logging.info(
            f"🧠 Aprendizaje NFL aplicado: Localía={memoria['ventaja_local']:+.1f} | Sesgos={len(memoria['sesgo_equipos'])} equipos."
        )
    except Exception as e:
        logging.warning(f"Error en módulo de aprendizaje NFL: {e}")

    return memoria


def analizar_contexto_gemini_nfl(partidos, alertas):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or not partidos:
        logging.warning("⚠️ GEMINI_API_KEY vacía o sin partidos para analizar.")
        return {}

    resumen_juegos = []
    for p in partidos:
        tag_elim_l = " [ELIMINADO/DRAFT]" if p.get("eliminado_loc") else ""
        tag_elim_v = " [ELIMINADO/DRAFT]" if p.get("eliminado_vis") else ""
        resumen_juegos.append(
            f"{p['local']} ({p.get('record_loc', 'N/D')}{tag_elim_l}) vs {p['visitante']} ({p.get('record_vis', 'N/D')}{tag_elim_v}) "
            f"(Spread local: {p['spread_local']:+.1f}, Total: {p['linea']}, Viento: {p['viento_efectivo']} mph, "
            f"Lluvia: {p.get('lluvia_mm', 0.0)} mm, Nieve: {p.get('nieve_cm', 0.0)} cm, Techado: {p['es_techado']})"
        )
    alertas_clave = [a for a in alertas if a.get("posicion") in {"QB", "RB", "WR", "TE"}][:30]

    prompt = (
        "Eres un analista cuantitativo de la NFL. Para cada partido listado, da un resumen táctico breve (máx 20 palabras) "
        "considerando clima (viento/lluvia/nieve), lesiones y si algún equipo está eliminado (riesgo de suplentes o Draft 2027), "
        "y un ajuste ofensivo conservador entre -2.0 y +2.0 puntos si hay factor clave.\n"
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


def generar_picks_jugadores_nfl(
    equipo_local,
    equipo_visita,
    es_techado,
    viento_mph,
    lluvia_mm,
    nieve_cm,
    alerta_clima,
    df_jugadores=None,
    props_patron=None,
    jugadores_fuera=None,
    jugadores_duda=None,
    jugadores_con_linea=None,
):
    picks = []
    if props_patron:
        picks.append("🔥 <b>Props de Alta Probabilidad vs Casa (Yardas, Acarreos, Recepciones y FG):</b>")
        for pr in props_patron[:4]:
            picks.append(f"✅ <b>{pr['texto']}</b> — <i>{pr['detalle']}</i>")

    if df_jugadores is None or df_jugadores.empty:
        return "<br>".join(picks) if picks else "Sin base de jugadores aún (ejecuta sync_jugadores_nfl.py)."

    fuera_set = jugadores_fuera or set()
    duda_set = jugadores_duda or set()
    con_linea_set = jugadores_con_linea or set()
    mal_clima = (not es_techado) and (alerta_clima or viento_mph >= 15.0 or lluvia_mm >= 1.0 or nieve_cm >= 0.5)

    for eq in [equipo_local, equipo_visita]:
        df_eq = df_jugadores[df_jugadores["Equipo"].apply(lambda x: normalizar_texto(eq) in normalizar_texto(str(x)))].copy()
        if df_eq.empty:
            continue

        df_eq["jug_norm"] = df_eq["Jugador"].apply(normalizar_texto)
        df_eq = df_eq[~df_eq["jug_norm"].isin(fuera_set)]
        if df_eq.empty:
            continue

        if con_linea_set:
            df_con_linea = df_eq[df_eq["jug_norm"].isin(con_linea_set)]
            if not df_con_linea.empty:
                df_eq = df_con_linea

        if "Fecha" in df_eq.columns and df_eq["Fecha"].notna().any():
            ultima_fecha = df_eq["Fecha"].astype(str).max()
            activos_ultimo = set(df_eq[df_eq["Fecha"].astype(str) == ultima_fecha]["jug_norm"].unique())
            if activos_ultimo:
                df_eq = df_eq[df_eq["jug_norm"].isin(activos_ultimo)]
        elif "Event_ID" in df_eq.columns and df_eq["Event_ID"].notna().any():
            ultimo_evento = df_eq["Event_ID"].iloc[-1]
            activos_ultimo = set(df_eq[df_eq["Event_ID"] == ultimo_evento]["jug_norm"].unique())
            if activos_ultimo:
                df_eq = df_eq[df_eq["jug_norm"].isin(activos_ultimo)]

        if df_eq.empty:
            continue

        qbs_equipo = set(df_eq[df_eq["Categoria"] == "passing"]["jug_norm"].unique())

        df_rush = df_eq[(df_eq["Categoria"] == "rushing") & (~df_eq["jug_norm"].isin(qbs_equipo))]
        rb_info = None
        if not df_rush.empty:
            grp_rb = df_rush.groupby("Jugador").agg(yds=("Yardas", "mean"), td=("TD", "mean"), car=("Acarreos", "mean")).sort_values("yds", ascending=False)
            if not grp_rb.empty and grp_rb.iloc[0]["yds"] >= 25:
                rb_nom = grp_rb.index[0]
                rb_row = grp_rb.iloc[0]
                tag_q = " ⚠️ <i>(Cuestionable)</i>" if normalizar_texto(rb_nom) in duda_set else ""
                rb_info = f"🏃 <b>{eq} (RB1): {rb_nom}</b>{tag_q} — Prom. {rb_row['yds']:.0f} yds tierra | {rb_row['car']:.1f} acarreos | {rb_row['td']:.2f} TD/j"

        df_pass = df_eq[df_eq["Categoria"] == "passing"]
        qb_info = None
        if not df_pass.empty:
            grp_qb = df_pass.groupby("Jugador").agg(yds=("Yardas", "mean"), td=("TD", "mean")).sort_values("yds", ascending=False)
            if not grp_qb.empty and grp_qb.iloc[0]["yds"] >= 140:
                qb_nom = grp_qb.index[0]
                qb_row = grp_qb.iloc[0]
                tag_q = " ⚠️ <i>(Cuestionable)</i>" if normalizar_texto(qb_nom) in duda_set else ""
                qb_info = f"🎯 <b>{eq} (QB1): {qb_nom}</b>{tag_q} — Prom. {qb_row['yds']:.0f} yds pase | {qb_row['td']:.2f} TD/j"

        df_rec = df_eq[df_eq["Categoria"] == "receiving"]
        wr_info = None
        if not df_rec.empty:
            grp_wr = df_rec.groupby("Jugador").agg(tgts=("Targets", "mean"), rec=("Recepciones", "mean"), yds=("Yardas", "mean"), td=("TD", "mean")).sort_values(["tgts", "yds"], ascending=False)
            if not grp_wr.empty and grp_wr.iloc[0]["tgts"] >= 4:
                wr_nom = grp_wr.index[0]
                wr_row = grp_wr.iloc[0]
                tag_q = " ⚠️ <i>(Cuestionable)</i>" if normalizar_texto(wr_nom) in duda_set else ""
                wr_info = f"🙌 <b>{eq} (Obj. #1): {wr_nom}</b>{tag_q} — {wr_row['rec']:.1f} rec / {wr_row['tgts']:.1f} tgts | {wr_row['yds']:.0f} yds | {wr_row['td']:.2f} TD/j"

        k_info = None
        if "FG_Anotados" in df_eq.columns:
            df_k = df_eq[df_eq["Categoria"] == "kicking"]
            if not df_k.empty:
                grp_k = df_k.groupby("Jugador").agg(fg=("FG_Anotados", "mean"), fga=("FG_Intentados", "mean")).sort_values("fga", ascending=False)
                if not grp_k.empty and grp_k.iloc[0]["fga"] >= 1.5:
                    k_nom = grp_k.index[0]
                    k_row = grp_k.iloc[0]
                    k_info = f"👟 <b>{eq} (K): {k_nom}</b> — Prom. {k_row['fg']:.1f} FG anotados / {k_row['fga']:.1f} intentos"

        if mal_clima:
            if rb_info:
                picks.append(rb_info + " <i>[Prioridad por mal clima]</i>")
        else:
            for item in (qb_info, wr_info, rb_info, k_info):
                if item:
                    picks.append(item)

    if mal_clima:
        det_clima = []
        if viento_mph >= 15.0:
            det_clima.append(f"Viento {viento_mph:.0f} mph")
        if lluvia_mm >= 1.0:
            det_clima.append(f"Lluvia {lluvia_mm:.1f} mm")
        if nieve_cm >= 0.5:
            det_clima.append(f"Nieve {nieve_cm:.1f} cm")
        picks.insert(0, f"🌧️ <b>Estrategia Climática ({' / '.join(det_clima)}):</b> Se prioriza <b>ataque terrestre (RB)</b> y <b>Under en yardas de pase</b>.")

    return "<br>".join(picks) if picks else "Sin promedios suficientes de jugadores activos para este encuentro."


def proyectar_gauss_legendre_nfl(off_loc, def_loc, off_vis, def_vis, memoria, local, visitante):
    media_liga = 22.0
    off_l = (0.85 * off_loc + 0.15 * media_liga) + memoria["sesgo_equipos"].get(local, 0.0)
    def_l = 0.85 * def_loc + 0.15 * media_liga
    off_v = (0.85 * off_vis + 0.15 * media_liga) + memoria["sesgo_equipos"].get(visitante, 0.0)
    def_v = 0.85 * def_vis + 0.15 * media_liga

    proy_loc = (off_l + def_v) / 2.0
    proy_vis = (off_v + def_l) / 2.0

    return float(np.clip(proy_loc, 10.0, 38.0)), float(np.clip(proy_vis, 10.0, 38.0))


def obtener_clima_open_meteo(local_team, event_date_iso):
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
            f"&hourly=wind_speed_10m,wind_gusts_10m,precipitation,snowfall"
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
        lluvias = hourly.get("precipitation", [])
        nieves = hourly.get("snowfall", [])

        if hora_objetivo in tiempos:
            idx = tiempos.index(hora_objetivo)
            v_sostenido = float(vientos[idx]) if idx < len(vientos) and vientos[idx] is not None else 0.0
            v_racha = float(rachas[idx]) if idx < len(rachas) and rachas[idx] is not None else 0.0
            lluvia_mm = float(lluvias[idx]) if idx < len(lluvias) and lluvias[idx] is not None else 0.0
            nieve_cm = float(nieves[idx]) if idx < len(nieves) and nieves[idx] is not None else 0.0
            return {
                "viento_mph": round(max(v_sostenido, v_racha * 0.75), 1),
                "lluvia_mm": round(lluvia_mm, 1),
                "nieve_cm": round(nieve_cm, 1),
            }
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
        return True, 0.0, 0.0, 0.0

    clima_om = obtener_clima_open_meteo(local_team, event.get("date"))
    if clima_om is not None:
        return False, clima_om["viento_mph"], clima_om["lluvia_mm"], clima_om["nieve_cm"]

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
        wind_match = re.search(r"(\d+(?:\.\d+)?)\s*mph", desc_clima)
        if wind_match:
            viento_mph = float(wind_match.group(1))

    lluvia_mm = 2.0 if any(k in desc_clima for k in ("rain", "shower", "storm")) else 0.0
    nieve_cm = 1.5 if any(k in desc_clima for k in ("snow", "flurr", "blizzard")) else 0.0

    return False, round(viento_mph, 1), lluvia_mm, nieve_cm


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
                        impacto = "ALTO (-4% Ofensiva)"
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

    mapa_odds = obtener_lineas_principales("americanfootball_nfl")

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

            es_techado, viento_mph, lluvia_mm, nieve_cm = extraer_clima_y_estadio_nfl(event, comp_data, summary_json, local_team)
            qb_out_loc, skill_loc, fuera_loc, duda_loc, al_loc = detectar_lesiones_nfl(summary_json, local_team)
            qb_out_vis, skill_vis, fuera_vis, duda_vis, al_vis = detectar_lesiones_nfl(summary_json, visitante_team)
            todas_las_alertas.extend(al_loc + al_vis)

            ajustes = evaluar_factores_contextuales_nfl(
                local_team, visitante_team,
                es_techado=es_techado, viento_mph=viento_mph,
                qb_out_local=qb_out_loc, qb_out_visita=qb_out_vis
            )

            alerta_precip = (not es_techado) and (lluvia_mm >= 1.0 or nieve_cm >= 0.5)
            factor_precip = 0.94 if (not es_techado and nieve_cm >= 0.5) else (0.96 if (not es_techado and lluvia_mm >= 1.5) else 1.0)

            mult_skill_loc = max(0.92, 1.0 - (0.04 * min(skill_loc, 2)))
            mult_skill_vis = max(0.92, 1.0 - (0.04 * min(skill_vis, 2)))

            base_loc = stats_reales.get(local_team, {"off": TIERS_BASE_EQUIPOS.get(local_team, 22.0), "def": 22.0, "record": "N/D", "eliminado": False})
            base_vis = stats_reales.get(visitante_team, {"off": TIERS_BASE_EQUIPOS.get(visitante_team, 22.0), "def": 22.0, "record": "N/D", "eliminado": False})

            off_loc = base_loc["off"] * ajustes["factor_local"] * mult_skill_loc * factor_precip
            off_vis = base_vis["off"] * ajustes["factor_visita"] * mult_skill_vis * factor_precip

            notas_extra = [ajustes["nota_analitica"]] if ajustes.get("nota_analitica") else []
            if not es_techado and lluvia_mm >= 1.0:
                notas_extra.append(f"🌧️ Lluvia detectada ({lluvia_mm:.1f} mm/h); reduce eficiencia aérea.")
            if not es_techado and nieve_cm >= 0.5:
                notas_extra.append(f"❄️ Nieve detectada ({nieve_cm:.1f} cm/h); impacto alto en pases.")
            if base_loc.get("eliminado") and base_vis.get("eliminado"):
                notas_extra.append("⚠️ Ambos equipos eliminados (riesgo Draft 2027 / rotación de suplentes).")
            elif base_loc.get("eliminado"):
                notas_extra.append(f"⚠️ {local_team} ({base_loc.get('record')}) eliminado; posible enfoque Draft 2027.")
            elif base_vis.get("eliminado"):
                notas_extra.append(f"⚠️ {visitante_team} ({base_vis.get('record')}) eliminado; posible enfoque Draft 2027.")

            linea_apuesta, spread_local, tiene_odds = 44.5, 0.0, False
            ml_local, ml_visita = 1.90, 1.90
            spread_loc_odds, spread_vis_odds = 1.90, 1.90
            over_odds, under_odds = 1.90, 1.90
            odds_event_id = ""
            bookmaker = "ESPN"

            odds_casa = buscar_linea_partido(mapa_odds, local_team, visitante_team)
            if odds_casa:
                odds_event_id = odds_casa.get("odds_event_id", "")
                bookmaker = odds_casa.get("bookmaker", "Casa")
                if odds_casa.get("total_line"):
                    linea_apuesta = float(odds_casa["total_line"])
                    tiene_odds = True
                if odds_casa.get("spread_home") is not None:
                    spread_local = float(odds_casa["spread_home"])
                    tiene_odds = True
                if odds_casa.get("ml_home"):
                    ml_local = float(odds_casa["ml_home"])
                if odds_casa.get("ml_away"):
                    ml_visita = float(odds_casa["ml_away"])
                spread_loc_odds = float(odds_casa.get("spread_home_odds", 1.90))
                spread_vis_odds = float(odds_casa.get("spread_away_odds", 1.90))
                over_odds = float(odds_casa.get("over_odds", 1.90))
                under_odds = float(odds_casa.get("under_odds", 1.90))
            elif comp_data.get("odds"):
                o0 = comp_data.get("odds")[0]
                if o0.get("overUnder"):
                    linea_apuesta = float(o0.get("overUnder"))
                    tiene_odds = True
                if o0.get("spread"):
                    spread_local = float(o0.get("spread"))
                    if o0.get("homeTeamOdds", {}).get("favorite") and spread_local > 0:
                        spread_local = -spread_local
                ml_local = americano_a_decimal(o0.get("homeTeamOdds", {}).get("moneyLine"), 1.90)
                ml_visita = americano_a_decimal(o0.get("awayTeamOdds", {}).get("moneyLine"), 1.90)

            partidos.append({
                "fecha": fecha_obj.strftime("%Y-%m-%d"),
                "local": local_team,
                "visitante": visitante_team,
                "record_loc": base_loc.get("record", "N/D"),
                "record_vis": base_vis.get("record", "N/D"),
                "eliminado_loc": base_loc.get("eliminado", False),
                "eliminado_vis": base_vis.get("eliminado", False),
                "off_loc": off_loc,
                "def_loc": base_loc["def"],
                "off_vis": off_vis,
                "def_vis": base_vis["def"],
                "linea": linea_apuesta,
                "spread_local": spread_local,
                "ml_local": ml_local,
                "ml_visita": ml_visita,
                "spread_loc_odds": spread_loc_odds,
                "spread_vis_odds": spread_vis_odds,
                "over_odds": over_odds,
                "under_odds": under_odds,
                "odds_event_id": odds_event_id,
                "bookmaker": bookmaker,
                "es_techado": es_techado,
                "viento_efectivo": viento_mph,
                "lluvia_mm": lluvia_mm,
                "nieve_cm": nieve_cm,
                "home_qb_out": 1 if qb_out_loc else 0,
                "away_qb_out": 1 if qb_out_vis else 0,
                "jugadores_fuera": fuera_loc | fuera_vis,
                "jugadores_duda": duda_loc | duda_vis,
                "tiene_odds": tiene_odds,
                "nota_contexto": " | ".join(notas_extra),
                "alerta_clima": bool(ajustes["clima_extremo"] or alerta_precip),
            })

    nlp_data = analizar_contexto_gemini_nfl(partidos, todas_las_alertas)
    for p in partidos:
        llave = f"{p['local']} vs {p['visitante']}"
        info = nlp_data.get(llave, {})
        adj_l = float(np.clip(float(info.get("ajuste_local", 0.0)), -2.0, 2.0))
        adj_v = float(np.clip(float(info.get("ajuste_visita", 0.0)), -2.0, 2.0))
        p["off_loc"] = max(10.0, p["off_loc"] + adj_l)
        p["off_vis"] = max(10.0, p["off_vis"] + adj_v)
        p["nlp_resumen"] = info.get("resumen", "")

    with open(ARCHIVO_LESIONES, "w", encoding="utf-8") as f:
        json.dump(
            {
                "ultima_actualizacion": datetime.now(timezone(timedelta(hours=-6))).strftime("%Y-%m-%d %H:%M UTC-6"),
                "mensaje_general": "🏥 Reporte médico NFL actualizado.",
                "alertas_criticas": todas_las_alertas,
            },
            f,
            ensure_ascii=False,
            indent=4,
        )
    return partidos


def seleccionar_mejor_pick_nfl(p, margen_proy, prom_simulado, memoria, props_patron, memoria_equipos=None):
    std_m = memoria["std_margen"]
    std_t = memoria["std_total"]
    candidatos = []

    for pr in props_patron[:4]:
        if pr.get("prob", 0) >= 0.70:
            candidatos.append(pr)

    if p["alerta_clima"] and p["tiene_odds"]:
        prob_u = float(norm.cdf((p["linea"] - prom_simulado + 2.5) / std_t))
        if prob_u >= 0.72:
            clima_txt = f"Viento {p['viento_efectivo']} mph"
            if p.get("lluvia_mm", 0.0) >= 1.0:
                clima_txt += f" · Lluvia {p['lluvia_mm']} mm"
            if p.get("nieve_cm", 0.0) >= 0.5:
                clima_txt += f" · Nieve {p['nieve_cm']} cm"
            candidatos.append({
                "tipo": "Totales Clima (Under)",
                "texto": f"Bajas (Under) {p['linea']} @ {p['under_odds']:.2f}",
                "detalle": f"{clima_txt} · Proy {prom_simulado:.1f} · Prob {prob_u*100:.1f}%",
                "prob": prob_u,
                "ev": (prob_u * p["under_odds"]) - 1.0,
                "momio": p["under_odds"],
                "score": round((prob_u * 100) + 5.0, 1),
            })

    spread_loc = p["spread_local"]
    trampa_vegas = (
        p["tiene_odds"]
        and abs(spread_loc) >= 4.0
        and ((spread_loc < 0 and margen_proy < -1.5) or (spread_loc > 0 and margen_proy > 1.5))
        and not (p["home_qb_out"] or p["away_qb_out"])
    )

    ambos_eliminados = bool(p.get("eliminado_loc") and p.get("eliminado_vis"))

    if not trampa_vegas:
        prob_ml_loc = float(norm.cdf(margen_proy / std_m))
        prob_ml_vis = 1.0 - prob_ml_loc
        for eq, prob_ml, momio, es_fav_vegas, margen_eq in [
            (p["local"], prob_ml_loc, p["ml_local"], spread_loc < 0, margen_proy),
            (p["visitante"], prob_ml_vis, p["ml_visita"], spread_loc > 0, -margen_proy),
        ]:
            ajuste_mem, nota_mem = obtener_ajuste_memoria_partido_nfl(
                memoria_equipos, eq, margen_eq
            )
            extra_mem = f" · 🧠 {nota_mem}" if nota_mem else ""
            prob_req = 0.74 if ambos_eliminados else (0.63 if (p["tiene_odds"] and es_fav_vegas) else 0.69)
            score_ml = (prob_ml * 100) + (6.0 if es_fav_vegas else 0.0) + ajuste_mem
            if 1.04 <= momio <= 1.80 and prob_ml >= prob_req and score_ml >= 68.0:
                candidatos.append({
                    "tipo": "Moneyline Seguro NFL",
                    "texto": f"{eq} a Ganar (ML) @ {momio:.2f}",
                    "detalle": f"Prob {prob_ml*100:.1f}% · Consenso ({p['bookmaker']}){extra_mem}",
                    "prob": prob_ml,
                    "ev": (prob_ml * momio) - 1.0,
                    "momio": momio,
                    "score": round(score_ml, 1),
                })

    candidatos.sort(key=lambda x: x["score"], reverse=True)
    mejor = candidatos[0] if candidatos else None

    lineas = [
        f"• <b>Análisis ({p['bookmaker']}):</b> Modelo proyecta {p['local'] if margen_proy > 0 else p['visitante']} por {abs(margen_proy):.1f} pts | Total: {prom_simulado:.1f} vs {p['linea']}."
    ]
    if p["nota_contexto"]:
        lineas.append(f"• <b>Contexto NFL:</b> {p['nota_contexto']}")
    if p.get("nlp_resumen"):
        lineas.append(f"📰 <b>Gemini NLP:</b> <i>{p['nlp_resumen']}</i>")

    if mejor:
        lineas.append(f"🎯 <b>Mejor Opción ({mejor['tipo']}):</b> <b>{mejor['texto']}</b> [{mejor['detalle']}]")
    elif trampa_vegas:
        lineas.append("🛑 <b>Veredicto (Filtro de Humildad):</b> Contradicción fuerte contra Las Vegas. <i>NO APOSTAR.</i>")
    else:
        lineas.append("🛑 <b>Veredicto:</b> Ningún mercado alcanza probabilidad segura. <i>NO APOSTAR.</i>")

    return "<br>".join(lineas), mejor


def simular_partido_nfl(p, memoria, df_jugadores=None, memoria_equipos=None):
    proy_loc_base, proy_vis_base = proyectar_gauss_legendre_nfl(
        p["off_loc"], p["def_loc"], p["off_vis"], p["def_vis"], memoria, p["local"], p["visitante"]
    )

    proy_loc_final = proy_loc_base + memoria["ventaja_local"]
    proy_vis_final = proy_vis_base
    promedio_simulado = proy_loc_final + proy_vis_final
    margen_proyectado = proy_loc_final - proy_vis_final

    prob_loc = float(norm.cdf(margen_proyectado / memoria["std_margen"]))
    pred_ganador = p["local"] if prob_loc >= 0.5 else p["visitante"]

    hoy_mx = datetime.now(timezone(timedelta(hours=-6))).strftime("%Y-%m-%d")
    props_patron = []
    jugadores_con_linea = set()
    if p.get("fecha") == hoy_mx and p.get("odds_event_id") and df_jugadores is not None and not df_jugadores.empty:
        props_raw = obtener_player_props(
            "americanfootball_nfl",
            p["odds_event_id"],
            [
                "player_pass_yds",
                "player_rush_yds",
                "player_reception_yds",
                "player_receptions",
                "player_rush_attempts",
                "player_field_goals",
            ],
        )
        jugadores_con_linea = {
            normalizar_texto(pr.get("jugador", ""))
            for pr in props_raw
            if pr.get("jugador")
        }
        props_patron = evaluar_patrones_props_nfl(
            props_raw,
            df_jugadores,
            es_techado=p["es_techado"],
            viento_mph=p["viento_efectivo"],
            lluvia_mm=p.get("lluvia_mm", 0.0),
            nieve_cm=p.get("nieve_cm", 0.0),
            jugadores_fuera=p.get("jugadores_fuera"),
            local=p["local"],
            visitante=p["visitante"],
            def_loc=p["def_loc"],
            def_vis=p["def_vis"],
            media_liga=22.0,
            spread_abs=abs(p["spread_local"]),
            spread_local=p["spread_local"],
        )
        registrar_props_auditoria(props_patron, "NFL", p["fecha"], p["local"], p["visitante"])

    recomendacion, mejor_pick = seleccionar_mejor_pick_nfl(
        p, margen_proyectado, promedio_simulado, memoria, props_patron, memoria_equipos=memoria_equipos
    )

    if mejor_pick and mejor_pick["score"] >= 80.0:
        semaforo_ganador = "🟢 VERDE (Tier A - Alta Confianza)"
    elif mejor_pick and mejor_pick["score"] >= 70.0:
        semaforo_ganador = "🟡 AMARILLO (Tier B - Confianza Media)"
    else:
        semaforo_ganador = "🔴 ROJO (Evitar)"

    picks_jugadores = generar_picks_jugadores_nfl(
        p["local"],
        p["visitante"],
        p["es_techado"],
        p["viento_efectivo"],
        p.get("lluvia_mm", 0.0),
        p.get("nieve_cm", 0.0),
        p["alerta_clima"],
        df_jugadores=df_jugadores,
        props_patron=props_patron,
        jugadores_fuera=p.get("jugadores_fuera"),
        jugadores_duda=p.get("jugadores_duda"),
        jugadores_con_linea=jugadores_con_linea,
    )

    return {
        "Fecha": p["fecha"],
        "home_team": p["local"],
        "away_team": p["visitante"],
        "Pred_Ganador": pred_ganador,
        "Prob_Ganador_Pct": round(max(prob_loc, 1.0 - prob_loc) * 100.0, 1),
        "Semaforo_Ganador": semaforo_ganador,
        "spread_line": p["spread_local"],
        "total_line": p["linea"],
        "Promedio_Simulado": round(promedio_simulado, 1),
        "Proy_Local": round(proy_loc_final, 1),
        "Proy_Visita": round(proy_vis_final, 1),
        "es_techado": p["es_techado"],
        "viento_efectivo": p["viento_efectivo"],
        "home_qb_out": p["home_qb_out"],
        "away_qb_out": p["away_qb_out"],
        "Recomendacion_Autonoma": recomendacion,
        "Picks_Jugadores": picks_jugadores,
        "Parley_Pick": mejor_pick["texto"] if mejor_pick else "",
        "Parley_Prob": round(mejor_pick["prob"] * 100, 1) if mejor_pick else 0.0,
        "Parley_Score": round(mejor_pick["score"], 1) if mejor_pick else 0.0,
        "Parley_EV": round(mejor_pick["ev"] * 100, 1) if mejor_pick else 0.0,
        "Parley_Tipo": mejor_pick["tipo"] if mejor_pick else "",
    }


if __name__ == "__main__":
    logging.info("🏈 Iniciando bot predictivo NFL (Memoria por Escenarios + DvP + Auditoría Props)...")
    sincronizar_jugadores_nfl(dias_atras=35)
    auditar_props_historicos()
    actualizar_resultados_historicos_nfl()
    memoria_aprendida = aprender_de_errores_nfl()
    memoria_equipos = sincronizar_memoria_nfl()
    stats_reales = obtener_stats_reales_equipos_nfl(dias_atras=35)

    df_jugadores = pd.DataFrame()
    if os.path.exists(ARCHIVO_JUGADORES_NFL):
        try:
            df_jugadores = pd.read_csv(ARCHIVO_JUGADORES_NFL, encoding="utf-8-sig")
        except Exception:
            pass

    partidos = obtener_cartelera_nfl(stats_reales, dias_adelante=4)
    if partidos:
        resultados = [
            simular_partido_nfl(
                p, memoria_aprendida, df_jugadores=df_jugadores, memoria_equipos=memoria_equipos
            )
            for p in partidos
        ]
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

        logging.info("✨ Pronósticos NFL generados con éxito.")
    else:
        logging.warning("No se encontraron partidos NFL programados.")
