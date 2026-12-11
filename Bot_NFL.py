from datetime import datetime, timezone, timedelta
import json
import logging
import os
import re
import unicodedata
import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize
from scipy.stats import norm

# Importamos tu nuevo módulo de contexto NFL
from NFL_Contex_Factory import evaluar_factores_contextuales_nfl

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

ARCHIVO_HISTORIAL = "historial_evaluaciones_nfl.csv"
ARCHIVO_LESIONES = "alertas_lesiones_nfl.json"

# Endpoint de la NFL en ESPN
ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"

# Tiers base ofensivos NFL (Promedio de puntos por partido)
TIERS_BASE_EQUIPOS = {
    "Ravens": 28.5, "49ers": 27.5, "Lions": 27.0, "Bills": 26.5, "Dolphins": 26.0,
    "Cowboys": 25.5, "Eagles": 25.0, "Chiefs": 24.5, "Rams": 24.0, "Texans": 23.5,
    "Packers": 23.5, "Bengals": 23.0, "Browns": 22.5, "Saints": 22.0, "Bears": 21.5,
    "Colts": 21.5, "Jaguars": 21.0, "Buccaneers": 21.0, "Seahawks": 20.5, "Falcons": 20.0,
    "Chargers": 20.0, "Vikings": 19.5, "Raiders": 19.0, "Broncos": 18.5, "Cardinals": 18.0,
    "Commanders": 18.0, "Steelers": 17.5, "Titans": 17.0, "Giants": 16.5, "Jets": 16.0,
    "Patriots": 15.0, "Panthers": 14.5
}

def normalizar_texto(texto):
    if not isinstance(texto, str): return ""
    return ''.join(c for c in unicodedata.normalize('NFD', texto) if unicodedata.category(c) != 'Mn').lower().strip()

def americano_a_decimal(price_american, default=1.90):
    try:
        p = float(price_american)
        if p > 0: return round(1.0 + (p / 100.0), 2)
        elif p < 0: return round(1.0 + (100.0 / abs(p)), 2)
    except Exception:
        pass
    return default

def estimar_momios_desde_spread_nfl(spread_equipo):
    """Estima momio ML realista para NFL. Los spreads de NFL generan momios ML muy distintos a la NBA."""
    if spread_equipo <= -10.0: return 1.15
    elif spread_equipo <= -7.0: return 1.30
    elif spread_equipo <= -3.0: return 1.55
    elif spread_equipo < 0: return 1.75
    elif spread_equipo == 0: return 1.90
    elif spread_equipo <= 3.0: return 2.30
    elif spread_equipo <= 7.0: return 3.40
    else: return 4.50

def pedido_espn(url, timeout=10, max_retries=3):
    for intento in range(max_retries):
        try:
            resp = requests.get(url, timeout=timeout)
            if resp.status_code == 200: return resp
        except Exception as e:
            pass
    return None

# ==============================================================================
# MOTOR MATEMÁTICO: NFL (Media de 22.5 pts)
# ==============================================================================

def proyectar_gauss_legendre_nfl(off_loc, def_loc, off_vis, def_vis, media_liga=22.5):
    nodos, pesos = np.polynomial.legendre.leggauss(3)

    esp_loc_base = (off_loc + def_vis) / 2.0
    esp_vis_base = (off_vis + def_loc) / 2.0
    base_puntos = esp_loc_base + esp_vis_base

    empuje_ofensivo = ((off_loc - media_liga) + (off_vis - media_liga)) / 2.0
    permeabilidad_def = ((def_loc - media_liga) + (def_vis - media_liga)) / 2.0

    valores_f = []
    for x in nodos:
        ajuste_nodo = (empuje_ofensivo + permeabilidad_def) * (1.0 + 0.5 * x)
        valores_f.append(base_puntos + ajuste_nodo)

    total_gauss = float(np.sum(pesos * np.array(valores_f)) / 2.0)
    ratio_loc = esp_loc_base / max(base_puntos, 1.0)
    
    proy_loc = total_gauss * ratio_loc
    proy_vis = total_gauss * (1.0 - ratio_loc)
    return proy_loc, proy_vis

# ==============================================================================
# EXTRACCIÓN DE LESIONES, QBS Y CLIMA DESDE ESPN
# ==============================================================================

def detectar_lesiones_qb_nfl(event_id, equipo):
    qb_out = False
    alertas = []
    url_summary = f"{ESPN_BASE}/summary?event={event_id}"
    resp = pedido_espn(url_summary)
    
    if resp and resp.status_code == 200:
        injuries = resp.json().get("injuries", [])
        for team_inj in injuries:
            team_name = team_inj.get("team", {}).get("displayName", "")
            if normalizar_texto(equipo) in normalizar_texto(team_name):
                for inj in team_inj.get("injuries", []):
                    status = inj.get("status", "").upper()
                    if "OUT" in status or "DOUBTFUL" in status:
                        jugador = inj.get("athlete", {}).get("displayName", "")
                        posicion = inj.get("athlete", {}).get("position", {}).get("abbreviation", "")
                        
                        if posicion == "QB":
                            qb_out = True
                            alertas.append({
                                "jugador": jugador, "equipo": equipo, "estatus": status,
                                "motivo": "QB1 Lesionado", "impacto_simulador": "CRÍTICO (-18% Ofensiva)"
                            })
    return qb_out, alertas

def obtener_cartelera_nfl(dias_adelante=4):
    partidos = []
    tz_mexico = timezone(timedelta(hours=-6))
    hoy_dt = datetime.now(tz_mexico).date()

    todas_las_alertas = []
    
    for offset in range(dias_adelante):
        fecha_obj = hoy_dt + timedelta(days=offset)
        fecha_api = fecha_obj.strftime("%Y%m%d")
        url = f"{ESPN_BASE}/scoreboard?dates={fecha_api}"
        
        resp = pedido_espn(url)
        if not resp or resp.status_code != 200: continue

        events = resp.json().get("events", [])
        for event in events:
            event_id = event.get("id")
            comp_data = event.get("competitions", [{}])[0]
            
            local_team, visitante_team = None, None
            for comp in comp_data.get("competitors", []):
                nombre = comp.get("team", {}).get("name", "")
                if comp.get("homeAway") == "home": local_team = nombre
                else: visitante_team = nombre

            if not local_team: continue

            # 1. Extraer Clima y Techo de ESPN
            weather_data = event.get("weather", {})
            es_techado = "indoor" in weather_data.get("displayValue", "").lower() or "dome" in weather_data.get("displayValue", "").lower()
            viento_mph = 0.0
            # Extraer velocidad del viento si está disponible (Ej. "65 degrees, 16 mph wind")
            wind_match = re.search(r'(\d+)\s*mph', weather_data.get("displayValue", ""))
            if wind_match: viento_mph = float(wind_match.group(1))

            # 2. Lesiones de QB
            qb_out_loc, al_loc = detectar_lesiones_qb_nfl(event_id, local_team)
            qb_out_vis, al_vis = detectar_lesiones_qb_nfl(event_id, visitante_team)
            todas_las_alertas.extend(al_loc + al_vis)

            # 3. Evaluar Factores NFL (Importado de tu nuevo context_factors)
            ajustes = evaluar_factores_contextuales_nfl(
                local_team, visitante_team, 
                es_techado=es_techado, viento_mph=viento_mph, 
                qb_out_local=qb_out_loc, qb_out_visita=qb_out_vis
            )

            off_loc = TIERS_BASE_EQUIPOS.get(local_team, 22.5) * ajustes["factor_local"]
            off_vis = TIERS_BASE_EQUIPOS.get(visitante_team, 22.5) * ajustes["factor_visita"]

            # 4. Líneas de Apuestas
            linea_apuesta = 44.5
            spread_local = 0.0
            tiene_odds = False
            
            odds_info = comp_data.get("odds", [])
            if odds_info:
                o0 = odds_info[0]
                if o0.get("overUnder"): 
                    linea_apuesta = float(o0.get("overUnder"))
                    tiene_odds = True
                if o0.get("spread"):
                    spread_local = float(o0.get("spread"))
                    home_fav = o0.get("homeTeamOdds", {}).get("favorite")
                    if home_fav and spread_local > 0: spread_local = -spread_local

            partidos.append({
                "fecha": fecha_obj.strftime("%Y-%m-%d"),
                "local": local_team, "visitante": visitante_team,
                "off_loc": off_loc, "off_vis": off_vis,
                "linea": linea_apuesta, "spread_local": spread_local,
                "es_techado": es_techado, "viento_efectivo": viento_mph,
                "home_qb_out": 1 if qb_out_loc else 0,
                "away_qb_out": 1 if qb_out_vis else 0,
                "tiene_odds": tiene_odds,
                "nota_contexto": ajustes["nota_analitica"],
                "alerta_clima": ajustes["clima_extremo"]
            })

    # Guardar Json de lesiones
    ahora = datetime.now(tz_mexico)
    datos_json = {"ultima_actualizacion": ahora.strftime("%Y-%m-%d %H:%M"), "alertas_criticas": todas_las_alertas}
    with open(ARCHIVO_LESIONES, "w", encoding="utf-8") as f:
        json.dump(datos_json, f, ensure_ascii=False, indent=4)

    return partidos

# ==============================================================================
# EVALUADOR FINANCIERO NFL (Buscando el 3 y el 7)
# ==============================================================================

def generar_recomendacion_nfl(local, visitante, margen_proy, prom_simulado, linea, spread_loc, alerta_clima, nota_contexto):
    lineas = [f"• <b>Análisis:</b> Modelo proyecta {local if margen_proy > 0 else visitante} por {abs(margen_proy):.1f} pts."]
    
    if nota_contexto: lineas.append(f"• <b>Contexto NFL:</b> {nota_contexto}")

    # 1. ALERTA DE CLIMA -> Recomendamos el UNDER
    if alerta_clima:
        lineas.append(f"🎯 <b>Apuesta Recomendada (Totales):</b> <b>Bajas (Under) de {linea}</b> [Clima severo impactará pases y goles de campo]")
        return "<br>".join(lineas)

    # 2. BUSCANDO NÚMEROS CLAVE (3 y 7) EN SPREAD
    if spread_loc < 0: # Local es favorito
        fav, dog = local, visitante
        spread_fav = spread_loc
        margen_fav = margen_proy
    else:
        fav, dog = visitante, local
        spread_fav = -spread_loc
        margen_fav = -margen_proy

    if margen_fav > abs(spread_fav) + 2.0:
        lineas.append(f"🎯 <b>Apuesta Recomendada (Spread):</b> <b>{fav} ({spread_fav:+.1f})</b> [Ventaja matemática cubriendo el margen]")
    elif margen_fav < abs(spread_fav) - 1.5:
        # Aquí el Underdog tiene valor. Compramos el número clave si está cerca.
        spread_dog = abs(spread_fav)
        linea_sugerida = 3.5 if spread_dog >= 2.5 and spread_dog <= 3.0 else (7.5 if spread_dog >= 6.5 and spread_dog <= 7.0 else spread_dog)
        lineas.append(f"🎯 <b>Apuesta Recomendada (Underdog):</b> <b>{dog} (+{linea_sugerida:.1f})</b> [Protección superando el número clave]")
    else:
        # 3. TOTALES SI EL SPREAD ESTÁ APRETADO
        if prom_simulado > linea + 3.5:
            lineas.append(f"🎯 <b>Alternativa Totales:</b> <b>Altas (Over) {linea}</b> [Proyección: {prom_simulado:.1f}]")
        elif prom_simulado < linea - 3.5:
            lineas.append(f"🎯 <b>Alternativa Totales:</b> <b>Bajas (Under) {linea}</b> [Proyección: {prom_simulado:.1f}]")
        else:
            lineas.append("🛑 <b>Veredicto:</b> Líneas muy ajustadas a Las Vegas. <i>Evitar lado.</i>")

    return "<br>".join(lineas)

# ==============================================================================
# SIMULADOR MONTE CARLO NFL
# ==============================================================================

def simular_partido_nfl(p):
    proy_loc_base, proy_vis_base = proyectar_gauss_legendre_nfl(p["off_loc"], 22.5, p["off_vis"], 22.5)
    
    n_sims = 2000
    puntos_loc_sim = np.clip(np.random.normal(proy_loc_base, 7.5, n_sims), 0, 55)
    puntos_vis_sim = np.clip(np.random.normal(proy_vis_base, 7.5, n_sims), 0, 55)
    
    promedio_simulado = float(np.mean(puntos_loc_sim + puntos_vis_sim))
    margen_proyectado = float(np.mean(puntos_loc_sim - puntos_vis_sim))
    
    prob_loc = float(np.sum(puntos_loc_sim > puntos_vis_sim) / n_sims)
    pred_ganador = p["local"] if prob_loc >= 0.5 else p["visitante"]
    prob_ganador_pct = max(prob_loc, 1 - prob_loc) * 100.0

    recomendacion = generar_recomendacion_nfl(
        p["local"], p["visitante"], margen_proyectado, promedio_simulado, 
        p["linea"], p["spread_local"], p["alerta_clima"], p["nota_contexto"]
    )

    return {
        "Fecha": p["fecha"],
        "home_team": p["local"],
        "away_team": p["visitante"],
        "Pred_Ganador": pred_ganador,
        "Prob_Ganador_Pct": round(prob_ganador_pct, 1),
        "spread_line": p["spread_local"],
        "total_line": p["linea"],
        "Promedio_Simulado": round(promedio_simulado, 1),
        "es_techado": p["es_techado"],
        "viento_efectivo": p["viento_efectivo"],
        "home_qb_out": p["home_qb_out"],
        "away_qb_out": p["away_qb_out"],
        "Recomendacion_Autonoma": recomendacion
    }

if __name__ == "__main__":
    logging.info("🏈 Iniciando bot predictivo NFL...")
    partidos = obtener_cartelera_nfl(dias_adelante=4)
    
    if partidos:
        resultados = [simular_partido_nfl(p) for p in partidos]
        df_new = pd.DataFrame(resultados)
        
        # En NFL guardamos como historial_evaluaciones_nfl.csv
        df_new.to_csv(ARCHIVO_HISTORIAL, index=False)
        logging.info("✨ Pronósticos NFL generados y guardados con éxito.")
    else:
        logging.warning("No se encontraron partidos NFL programados en los próximos días.")
