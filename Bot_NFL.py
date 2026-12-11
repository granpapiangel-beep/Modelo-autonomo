from datetime import datetime, timezone, timedelta
import json
import logging
import os
import re
import unicodedata
import numpy as np
import pandas as pd
import requests

from NFL_Contex_Factory import evaluar_factores_contextuales_nfl

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

ARCHIVO_HISTORIAL = "historial_evaluaciones_nfl.csv"
ARCHIVO_LESIONES = "alertas_lesiones_nfl.json"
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

def pedido_espn(url, timeout=10, max_retries=3):
    for intento in range(max_retries):
        try:
            resp = requests.get(url, timeout=timeout)
            if resp.status_code == 200: return resp
        except Exception:
            pass
    return None

# ==============================================================================
# 1. ACTUALIZACIÓN DE RESULTADOS REALES (El bot mira qué pasó en la realidad)
# ==============================================================================
def actualizar_resultados_historicos_nfl():
    if not os.path.exists(ARCHIVO_HISTORIAL):
        return
    try:
        df_hist = pd.read_csv(ARCHIVO_HISTORIAL)
        if df_hist.empty: return

        if "Puntaje_Local_Real" not in df_hist.columns:
            df_hist["Puntaje_Local_Real"] = np.nan
            df_hist["Puntaje_Visita_Real"] = np.nan
            df_hist["Evaluado"] = False

        for idx, row in df_hist.iterrows():
            if bool(row.get("Evaluado", False)) and pd.notna(row.get("Puntaje_Local_Real")):
                continue

            fecha_str = str(row.get("Fecha", ""))
            local = row.get("home_team", "")
            if not fecha_str or not local: continue

            fecha_api = fecha_str.replace("-", "")
            url = f"{ESPN_BASE}/scoreboard?dates={fecha_api}"
            resp = pedido_espn(url)
            if not resp: continue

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

# ==============================================================================
# 2. AUTO-AJUSTE (El bot aprende de sus errores)
# ==============================================================================
def aprender_de_errores_nfl():
    memoria = {
        "sesgo_equipos": {},
        "ventaja_local": 2.0,  # Promedio histórico en la NFL
        "std_margen": 13.5,    # Desviación estándar típica del margen NFL
        "std_total": 10.5      # Desviación estándar de los totales NFL
    }
    
    if not os.path.exists(ARCHIVO_HISTORIAL):
        return memoria

    try:
        df = pd.read_csv(ARCHIVO_HISTORIAL)
        eval_df = df[df.get("Puntaje_Local_Real").notna() & df.get("Puntaje_Visita_Real").notna()].copy()
        if len(eval_df) < 5: return memoria

        errores_total = []
        errores_margen = []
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

            # Si el modelo guardó proyecciones individuales
            if "Proy_Local" in row and pd.notna(row["Proy_Local"]):
                proy_l = float(row["Proy_Local"])
                proy_v = float(row["Proy_Visita"])
                errores_margen.append(real_margen - (proy_l - proy_v))
                errores_por_equipo.setdefault(loc, []).append(real_l - proy_l)
                errores_por_equipo.setdefault(vis, []).append(real_v - proy_v)

        # Calibración de variables
        if len(errores_total) >= 5:
            memoria["std_total"] = float(np.clip(np.std(errores_total), 8.5, 14.5))
        if len(errores_margen) >= 5:
            memoria["ventaja_local"] = float(np.clip(np.mean(errores_margen), 1.0, 3.5))
            memoria["std_margen"] = float(np.clip(np.std(errores_margen), 10.5, 16.5))

        for eq, errs in errores_por_equipo.items():
            if len(errs) >= 2:
                # Ajusta levemente el poder del equipo si el modelo se equivoca repetidamente
                memoria["sesgo_equipos"][eq] = float(np.clip(np.mean(errs) * 0.4, -4.5, 4.5))

        logging.info(f"🧠 Aprendizaje NFL aplicado: Localía={memoria['ventaja_local']:+.1f} | StdMargen={memoria['std_margen']:.1f} | Sesgos aplicados: {len(memoria['sesgo_equipos'])} equipos.")
    except Exception as e:
        logging.warning(f"Error en módulo de aprendizaje NFL: {e}")

    return memoria

# ==============================================================================
# MOTOR MATEMÁTICO: NFL
# ==============================================================================
def proyectar_gauss_legendre_nfl(off_loc, def_loc, off_vis, def_vis, memoria, local, visitante):
    nodos, pesos = np.polynomial.legendre.leggauss(3)
    media_liga = 22.5

    # Aplicamos lo aprendido por la IA sobre estos equipos
    off_loc += memoria["sesgo_equipos"].get(local, 0.0)
    off_vis += memoria["sesgo_equipos"].get(visitante, 0.0)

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

def detectar_lesiones_qb_nfl(event_id, equipo):
    qb_out = False
    alertas = []
    url_summary = f"{ESPN_BASE}/summary?event={event_id}"
    resp = pedido_espn(url_summary)
    
    if resp:
        for team_inj in resp.json().get("injuries", []):
            if normalizar_texto(equipo) in normalizar_texto(team_inj.get("team", {}).get("displayName", "")):
                for inj in team_inj.get("injuries", []):
                    status = inj.get("status", "").upper()
                    if "OUT" in status or "DOUBTFUL" in status:
                        if inj.get("athlete", {}).get("position", {}).get("abbreviation", "") == "QB":
                            qb_out = True
                            alertas.append({
                                "jugador": inj.get("athlete", {}).get("displayName", ""), 
                                "equipo": equipo, "estatus": status,
                                "motivo": "QB1 Lesionado", "impacto_simulador": "CRÍTICO (-18% Ofensiva)"
                            })
    return qb_out, alertas

def obtener_cartelera_nfl(dias_adelante=4):
    partidos = []
    hoy_dt = datetime.now(timezone(timedelta(hours=-6))).date()
    todas_las_alertas = []
    
    for offset in range(dias_adelante):
        fecha_obj = hoy_dt + timedelta(days=offset)
        resp = pedido_espn(f"{ESPN_BASE}/scoreboard?dates={fecha_obj.strftime('%Y%m%d')}")
        if not resp: continue

        for event in resp.json().get("events", []):
            event_id = event.get("id")
            comp_data = event.get("competitions", [{}])[0]
            
            local_team, visitante_team = None, None
            for comp in comp_data.get("competitors", []):
                nombre = comp.get("team", {}).get("name", "")
                if comp.get("homeAway") == "home": local_team = nombre
                else: visitante_team = nombre

            if not local_team: continue

            weather_data = event.get("weather", {})
            es_techado = "indoor" in weather_data.get("displayValue", "").lower() or "dome" in weather_data.get("displayValue", "").lower()
            wind_match = re.search(r'(\d+)\s*mph', weather_data.get("displayValue", ""))
            viento_mph = float(wind_match.group(1)) if wind_match else 0.0

            qb_out_loc, al_loc = detectar_lesiones_qb_nfl(event_id, local_team)
            qb_out_vis, al_vis = detectar_lesiones_qb_nfl(event_id, visitante_team)
            todas_las_alertas.extend(al_loc + al_vis)

            ajustes = evaluar_factores_contextuales_nfl(
                local_team, visitante_team, 
                es_techado=es_techado, viento_mph=viento_mph, 
                qb_out_local=qb_out_loc, qb_out_visita=qb_out_vis
            )

            off_loc = TIERS_BASE_EQUIPOS.get(local_team, 22.5) * ajustes["factor_local"]
            off_vis = TIERS_BASE_EQUIPOS.get(visitante_team, 22.5) * ajustes["factor_visita"]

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
                "local": local_team, "visitante": visitante_team,
                "off_loc": off_loc, "off_vis": off_vis,
                "linea": linea_apuesta, "spread_local": spread_local,
                "es_techado": es_techado, "viento_efectivo": viento_mph,
                "home_qb_out": 1 if qb_out_loc else 0, "away_qb_out": 1 if qb_out_vis else 0,
                "tiene_odds": tiene_odds, "nota_contexto": ajustes["nota_analitica"],
                "alerta_clima": ajustes["clima_extremo"]
            })

    with open(ARCHIVO_LESIONES, "w", encoding="utf-8") as f:
        json.dump({"ultima_actualizacion": datetime.now(timezone(timedelta(hours=-6))).strftime("%Y-%m-%d %H:%M"), "alertas_criticas": todas_las_alertas}, f, ensure_ascii=False, indent=4)
    return partidos

def generar_recomendacion_nfl(local, visitante, margen_proy, prom_simulado, linea, spread_loc, alerta_clima, nota_contexto):
    lineas = [f"• <b>Análisis:</b> Modelo proyecta {local if margen_proy > 0 else visitante} por {abs(margen_proy):.1f} pts."]
    if nota_contexto: lineas.append(f"• <b>Contexto NFL:</b> {nota_contexto}")

    if alerta_clima:
        lineas.append(f"🎯 <b>Apuesta Recomendada (Totales):</b> <b>Bajas (Under) de {linea}</b> [Clima severo impactará ofensivas]")
        return "<br>".join(lineas)

    if spread_loc < 0:
        fav, dog, spread_fav, margen_fav = local, visitante, spread_loc, margen_proy
    else:
        fav, dog, spread_fav, margen_fav = visitante, local, -spread_loc, -margen_proy

    if margen_fav > abs(spread_fav) + 2.0:
        lineas.append(f"🎯 <b>Apuesta Recomendada (Spread):</b> <b>{fav} ({spread_fav:+.1f})</b> [Ventaja matemática]")
    elif margen_fav < abs(spread_fav) - 1.5:
        lineas.append(f"🎯 <b>Apuesta Recomendada (Underdog):</b> <b>{dog} (+{abs(spread_fav):.1f})</b> [Protección valiosa de Vegas]")
    else:
        if prom_simulado > linea + 3.5: lineas.append(f"🎯 <b>Alternativa Totales:</b> <b>Altas (Over) {linea}</b> [Proyección: {prom_simulado:.1f}]")
        elif prom_simulado < linea - 3.5: lineas.append(f"🎯 <b>Alternativa Totales:</b> <b>Bajas (Under) {linea}</b> [Proyección: {prom_simulado:.1f}]")
        else: lineas.append("🛑 <b>Veredicto:</b> Líneas ajustadas. <i>Evitar lado.</i>")
    return "<br>".join(lineas)

def simular_partido_nfl(p, memoria):
    proy_loc_base, proy_vis_base = proyectar_gauss_legendre_nfl(p["off_loc"], 22.5, p["off_vis"], 22.5, memoria, p["local"], p["visitante"])
    
    n_sims = 2000
    puntos_loc_sim = np.clip(np.random.normal(proy_loc_base + memoria["ventaja_local"], 7.5, n_sims), 0, 55)
    puntos_vis_sim = np.clip(np.random.normal(proy_vis_base, 7.5, n_sims), 0, 55)
    
    promedio_simulado = float(np.mean(puntos_loc_sim + puntos_vis_sim))
    margen_proyectado = float(np.mean(puntos_loc_sim - puntos_vis_sim))
    
    prob_loc = float(np.sum(puntos_loc_sim > puntos_vis_sim) / n_sims)
    pred_ganador = p["local"] if prob_loc >= 0.5 else p["visitante"]

    recomendacion = generar_recomendacion_nfl(
        p["local"], p["visitante"], margen_proyectado, promedio_simulado, 
        p["linea"], p["spread_local"], p["alerta_clima"], p["nota_contexto"]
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
        "Recomendacion_Autonoma": recomendacion
    }

if __name__ == "__main__":
    logging.info("🏈 Iniciando bot predictivo NFL (Modo Aprendizaje Activo)...")
    actualizar_resultados_historicos_nfl()
    memoria_aprendida = aprender_de_errores_nfl()
    
    partidos = obtener_cartelera_nfl(dias_adelante=4)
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
                else: df_new.to_csv(ARCHIVO_HISTORIAL, index=False)
            except Exception: df_new.to_csv(ARCHIVO_HISTORIAL, index=False)
        else: df_new.to_csv(ARCHIVO_HISTORIAL, index=False)
            
        logging.info("✨ Pronósticos NFL generados y guardados con éxito.")
    else:
        logging.warning("No se encontraron partidos NFL programados.")
