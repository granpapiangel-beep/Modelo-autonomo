from datetime import datetime, timezone, timedelta
import json
import logging
import os
import unicodedata
import numpy as np
import pandas as pd

ARCHIVO_MEMORIA = "memoria_equipos_nba.json"
ARCHIVO_JUGADORES = "jugadores_nba_stats.csv"
ARCHIVO_HISTORIAL = "historial_evaluaciones_nba.csv"
ARCHIVO_PROPS = "historial_props.csv"

ESCENARIOS_BASE = (
    "FAV_ALTO_VS_DEBIL",
    "FAV_MODERADO",
    "DUELO_PAREJO",
    "UNDERDOG",
)


def _norm(texto):
    if not isinstance(texto, str):
        return ""
    return "".join(
        c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn"
    ).lower().strip()


def _hoy_mx():
    return datetime.now(timezone(timedelta(hours=-6))).strftime("%Y-%m-%d %H:%M UTC-6")


def cargar_memoria_equipos(ruta=ARCHIVO_MEMORIA):
    if os.path.exists(ruta):
        try:
            with open(ruta, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                data.setdefault("equipos", {})
                data.setdefault("juegos_auditados", [])
                return data
        except Exception as e:
            logging.warning(f"No se pudo leer {ruta}, creando memoria nueva: {e}")
    return {
        "ultima_actualizacion": _hoy_mx(),
        "juegos_auditados": [],
        "equipos": {},
    }


def guardar_memoria_equipos(memoria, ruta=ARCHIVO_MEMORIA):
    memoria["ultima_actualizacion"] = _hoy_mx()
    try:
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(memoria, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logging.error(f"Error guardando {ruta}: {e}")


def _inicializar_equipo(memoria, nombre_equipo):
    equipos = memoria.setdefault("equipos", {})
    if nombre_equipo not in equipos:
        equipos[nombre_equipo] = {
            "identidad": {
                "estrella_principal": "",
                "dependencia_estrella_pct": 0.0,
                "nivel_dependencia": "MEDIA",
                "riesgo_banca_rival_debil": False,
            },
            "plantilla_clave": [],
            "memoria_escenarios": {
                esc: {
                    "aciertos": 0,
                    "fallos": 0,
                    "ajuste_confianza": 0.0,
                    "ultima_nota": "",
                }
                for esc in ESCENARIOS_BASE
            },
            "observaciones_manuales": [],
        }
    else:
        mem_esc = equipos[nombre_equipo].setdefault("memoria_escenarios", {})
        for esc in ESCENARIOS_BASE:
            mem_esc.setdefault(
                esc,
                {"aciertos": 0, "fallos": 0, "ajuste_confianza": 0.0, "ultima_nota": ""},
            )
        equipos[nombre_equipo].setdefault("observaciones_manuales", [])
    return equipos[nombre_equipo]


def _cargar_tasas_props_por_jugador(ruta_props=ARCHIVO_PROPS):
    """Calcula el % real de acierto historico de cada jugador en historial_props.csv."""
    tasas = {}
    if not os.path.exists(ruta_props):
        return tasas
    try:
        df = pd.read_csv(ruta_props, encoding="utf-8-sig")
        if df.empty or "Acierto" not in df.columns:
            return tasas
        df_nba = df[(df["Liga"].astype(str).str.upper() == "NBA") & (df["Acierto"].notna())]
        for jug, grp in df_nba.groupby("Jugador"):
            total = len(grp)
            if total >= 2:
                aciertos = int(grp["Acierto"].astype(bool).sum())
                tasas[_norm(str(jug))] = {
                    "tasa": round(aciertos / total, 3),
                    "muestra": total,
                }
    except Exception as e:
        logging.warning(f"Error leyendo historial de props: {e}")
    return tasas


def actualizar_rectangulo_equipos(
    memoria=None,
    ruta_jugadores=ARCHIVO_JUGADORES,
    ruta_props=ARCHIVO_PROPS,
):
    """
    Construye/actualiza el rectangulo de cada equipo:
    - Estrella principal y % de dependencia en PRA.
    - Plantilla clave con minutos, PRA, consistencia (std) e historial real de props.
    """
    if memoria is None:
        memoria = cargar_memoria_equipos()

    if not os.path.exists(ruta_jugadores):
        logging.warning(f"No existe {ruta_jugadores}; no se pudo actualizar el rectangulo.")
        return memoria

    try:
        df = pd.read_csv(ruta_jugadores, encoding="utf-8-sig")
        if df.empty or "Equipo" not in df.columns or "PRA" not in df.columns:
            return memoria

        tasas_props = _cargar_tasas_props_por_jugador(ruta_props)

        for equipo, df_eq in df.groupby("Equipo"):
            equipo_str = str(equipo).strip()
            if not equipo_str:
                continue

            ficha = _inicializar_equipo(memoria, equipo_str)

            # Tomar los ultimos 10 juegos del equipo
            eventos_recientes = df_eq["Event_ID"].astype(str).unique()[:10]
            df_rec = df_eq[df_eq["Event_ID"].astype(str).isin(eventos_recientes)]

            # PRA total promedio del equipo por juego
            pra_por_juego = df_rec.groupby("Event_ID")["PRA"].sum()
            pra_equipo_prom = float(pra_por_juego.mean()) if not pra_por_juego.empty else 180.0

            plantilla = []
            for jug, df_j in df_rec.groupby("Jugador"):
                df_ok = df_j[df_j["MIN"] >= 14].head(8)
                if len(df_ok) < 3:
                    continue

                min_prom = float(df_ok["MIN"].mean())
                pts_prom = float(df_ok["PTS"].mean()) if "PTS" in df_ok.columns else 0.0
                pra_prom = float(df_ok["PRA"].mean())
                pra_std = float(df_ok["PRA"].std(ddof=0)) if len(df_ok) >= 2 else 0.0

                if pra_prom >= 34.0 or pts_prom >= 22.0:
                    rol = "ESTRELLA"
                elif min_prom >= 26.0:
                    rol = "TITULAR"
                else:
                    rol = "ROTACION"

                info_prop = tasas_props.get(_norm(str(jug)), {})
                plantilla.append({
                    "jugador": str(jug).strip(),
                    "rol": rol,
                    "min_prom": round(min_prom, 1),
                    "pts_prom": round(pts_prom, 1),
                    "pra_prom": round(pra_prom, 1),
                    "consistencia_std": round(pra_std, 2),
                    "tasa_acierto_prop": info_prop.get("tasa", None),
                    "muestra_props": info_prop.get("muestra", 0),
                })

            plantilla.sort(key=lambda x: x["pra_prom"], reverse=True)
            ficha["plantilla_clave"] = plantilla[:8]

            if plantilla and pra_equipo_prom > 0:
                top_jug = plantilla[0]
                dep_pct = round((top_jug["pra_prom"] / pra_equipo_prom) * 100.0, 1)
                if dep_pct >= 28.0:
                    nivel = "ALTA"
                elif dep_pct >= 22.0:
                    nivel = "MEDIA"
                else:
                    nivel = "BAJA"

                ficha["identidad"] = {
                    "estrella_principal": top_jug["jugador"],
                    "dependencia_estrella_pct": dep_pct,
                    "nivel_dependencia": nivel,
                    "riesgo_banca_rival_debil": bool(nivel == "ALTA"),
                }

        logging.info(f"Rectangulo NBA actualizado para {len(memoria['equipos'])} equipos.")
    except Exception as e:
        logging.error(f"Error actualizando rectangulo de equipos: {e}")

    return memoria


def clasificar_escenario_equipo(margen_proyectado_equipo):
    """Clasifica el escenario desde la perspectiva de un equipo segun su margen proyectado."""
    if margen_proyectado_equipo >= 7.5:
        return "FAV_ALTO_VS_DEBIL"
    if margen_proyectado_equipo >= 3.5:
        return "FAV_MODERADO"
    if margen_proyectado_equipo >= -3.5:
        return "DUELO_PAREJO"
    return "UNDERDOG"


def _recalcular_ajuste_escenario(registro):
    """Calcula el ajuste de confianza (-15 a +10 pts) segun aciertos vs fallos en ese escenario."""
    aciertos = int(registro.get("aciertos", 0))
    fallos = int(registro.get("fallos", 0))
    total = aciertos + fallos
    if total < 2:
        return 0.0
    tasa = aciertos / total
    # Referencia neutral: 60%. Arriba suma hasta +10, abajo resta hasta -15.
    peso_muestra = min(1.0, total / 6.0)
    ajuste = (tasa - 0.60) * 35.0 * peso_muestra
    return round(float(np.clip(ajuste, -15.0, 10.0)), 1)


def ejecutar_post_mortem_escenarios(memoria=None, ruta_historial=ARCHIVO_HISTORIAL):
    """
    Compara 'Lo que se creia' vs 'Lo que paso' en historial_evaluaciones_nba.csv
    y actualiza la memoria por escenario de cada equipo sin duplicar juegos ya auditados.
    """
    if memoria is None:
        memoria = cargar_memoria_equipos()

    if not os.path.exists(ruta_historial):
        return memoria

    try:
        df = pd.read_csv(ruta_historial)
        if df.empty or "Puntaje_Local_Real" not in df.columns:
            return memoria

        eval_df = df[df["Puntaje_Local_Real"].notna() & df["Puntaje_Visita_Real"].notna()].copy()
        auditados = set(memoria.get("juegos_auditados", []))
        nuevos_auditados = 0

        for _, row in eval_df.iterrows():
            fecha = str(row.get("Fecha", "")).strip()
            local = str(row.get("Local", "")).strip()
            visitante = str(row.get("Visitante", "")).strip()
            llave_juego = f"{fecha}|{local}|{visitante}"
            if not fecha or not local or llave_juego in auditados:
                continue

            real_l = float(row["Puntaje_Local_Real"])
            real_v = float(row["Puntaje_Visita_Real"])
            proy_l = float(row.get("Proy_Local", real_l))
            proy_v = float(row.get("Proy_Visita", real_v))
            pred_ganador = str(row.get("Pred_Ganador", "")).strip()

            margen_proy_loc = proy_l - proy_v
            margen_real_loc = real_l - real_v
            ganador_real = local if real_l > real_v else visitante

            for equipo, margen_proy, margen_real in (
                (local, margen_proy_loc, margen_real_loc),
                (visitante, -margen_proy_loc, -margen_real_loc),
            ):
                ficha = _inicializar_equipo(memoria, equipo)
                escenario = clasificar_escenario_equipo(margen_proy)
                reg = ficha["memoria_escenarios"][escenario]

                # Evaluar si el equipo cumplio con lo que se esperaba de el
                if escenario == "FAV_ALTO_VS_DEBIL":
                    # Como favorito alto se espera ganar con claridad (minimo +5 pts)
                    cumplio = margen_real >= 5.0
                elif escenario == "FAV_MODERADO":
                    cumplio = margen_real > 0
                elif escenario == "DUELO_PAREJO":
                    cumplio = (pred_ganador == ganador_real) if pred_ganador == equipo else (margen_real > -4.0)
                else:
                    # Como underdog cumple si gana o pierde por menos de lo proyectado
                    cumplio = margen_real >= (margen_proy + 2.0)

                if cumplio:
                    reg["aciertos"] += 1
                    reg["ultima_nota"] = f"{fecha}: Cumplio en {escenario} (Proy {margen_proy:+.1f} vs Real {margen_real:+.1f})."
                else:
                    reg["fallos"] += 1
                    reg["ultima_nota"] = f"{fecha}: Fallo en {escenario} (Proy {margen_proy:+.1f} vs Real {margen_real:+.1f})."

                reg["ajuste_confianza"] = _recalcular_ajuste_escenario(reg)

            auditados.add(llave_juego)
            nuevos_auditados += 1

        memoria["juegos_auditados"] = sorted(auditados)[-300:]
        if nuevos_auditados > 0:
            logging.info(f"Post-Mortem NBA actualizado: {nuevos_auditados} juegos nuevos procesados.")
    except Exception as e:
        logging.error(f"Error en Post-Mortem de escenarios: {e}")

    return memoria


def agregar_observacion_manual(equipo, escenario, observacion, ajuste_extra=0.0, ruta=ARCHIVO_MEMORIA):
    """Permite guardar una observacion humana (ej. efecto Shai en OKC) de forma persistente."""
    memoria = cargar_memoria_equipos(ruta)
    ficha = _inicializar_equipo(memoria, equipo)
    ficha["observaciones_manuales"].append({
        "fecha": _hoy_mx(),
        "escenario": escenario,
        "observacion": observacion,
        "ajuste_extra": float(np.clip(ajuste_extra, -15.0, 15.0)),
    })
    guardar_memoria_equipos(memoria, ruta)
    return memoria


def obtener_ajuste_memoria_partido(memoria, equipo, margen_proyectado_equipo):
    """
    Devuelve el ajuste de confianza (-20 a +15 pts) y una nota explicativa
    para usar directamente en bot_actualizado.py.
    """
    if not memoria or "equipos" not in memoria:
        return 0.0, ""

    ficha = memoria["equipos"].get(equipo)
    if not ficha:
        return 0.0, ""

    escenario = clasificar_escenario_equipo(margen_proyectado_equipo)
    reg = ficha.get("memoria_escenarios", {}).get(escenario, {})
    ajuste = float(reg.get("ajuste_confianza", 0.0))
    notas = []

    if ajuste != 0.0:
        notas.append(f"Memoria {equipo} ({escenario}): {ajuste:+.1f} pts")

    # Regla automatica de dependencia de estrella ante rival debil
    identidad = ficha.get("identidad", {})
    if escenario == "FAV_ALTO_VS_DEBIL" and identidad.get("riesgo_banca_rival_debil"):
        ajuste -= 5.0
        estrella = identidad.get("estrella_principal", "estrella")
        notas.append(f"Dependencia alta de {estrella} ({identidad.get('dependencia_estrella_pct', 0)}%)")

    # Sumar observaciones manuales que apliquen a este escenario
    for obs in ficha.get("observaciones_manuales", []):
        if obs.get("escenario") in (escenario, "TODOS"):
            ajuste += float(obs.get("ajuste_extra", 0.0))
            notas.append(f"Nota manual: {obs.get('observacion', '')}")

    ajuste = round(float(np.clip(ajuste, -20.0, 15.0)), 1)
    return ajuste, " | ".join(notas)


def obtener_perfil_jugador_memoria(memoria, equipo, jugador):
    """Devuelve la ficha del jugador desde el rectangulo del equipo para odds_api.py."""
    if not memoria or "equipos" not in memoria:
        return None
    ficha = memoria["equipos"].get(equipo)
    if not ficha:
        return None
    jug_n = _norm(jugador)
    for item in ficha.get("plantilla_clave", []):
        if _norm(item.get("jugador", "")) == jug_n:
            return item
    return None


def sincronizar_memoria_nba():
    """Flujo completo listo para llamar desde bot_actualizado.py."""
    memoria = cargar_memoria_equipos()
    memoria = actualizar_rectangulo_equipos(memoria)
    memoria = ejecutar_post_mortem_escenarios(memoria)
    guardar_memoria_equipos(memoria)
    return memoria


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    sincronizar_memoria_nba()
