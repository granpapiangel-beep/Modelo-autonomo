from datetime import datetime, timezone, timedelta
import json
import logging
import os
import unicodedata
import numpy as np
import pandas as pd

ARCHIVO_MEMORIA_NFL = "memoria_equipos_nfl.json"
ARCHIVO_JUGADORES_NFL = "jugadores_nfl_stats.csv"
ARCHIVO_HISTORIAL_NFL = "historial_evaluaciones_nfl.csv"
ARCHIVO_PROPS = "historial_props.csv"

ESCENARIOS_NFL = (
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


def cargar_memoria_equipos_nfl(ruta=ARCHIVO_MEMORIA_NFL):
    if os.path.exists(ruta):
        try:
            with open(ruta, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                data.setdefault("equipos", {})
                data.setdefault("juegos_auditados", [])
                return data
        except Exception as e:
            logging.warning(f"No se pudo leer {ruta}, creando memoria NFL nueva: {e}")
    return {
        "ultima_actualizacion": _hoy_mx(),
        "juegos_auditados": [],
        "equipos": {},
    }


def guardar_memoria_equipos_nfl(memoria, ruta=ARCHIVO_MEMORIA_NFL):
    memoria["ultima_actualizacion"] = _hoy_mx()
    try:
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(memoria, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logging.error(f"Error guardando {ruta}: {e}")


def _inicializar_equipo_nfl(memoria, nombre_equipo):
    equipos = memoria.setdefault("equipos", {})
    if nombre_equipo not in equipos:
        equipos[nombre_equipo] = {
            "identidad": {
                "qb_principal": "",
                "rb_principal": "",
                "wr_principal": "",
                "estilo_ofensivo": "EQUILIBRADO",
                "pct_yardas_pase": 50.0,
            },
            "plantilla_clave": [],
            "memoria_escenarios": {
                esc: {
                    "aciertos": 0,
                    "fallos": 0,
                    "ajuste_confianza": 0.0,
                    "ultima_nota": "",
                }
                for esc in ESCENARIOS_NFL
            },
            "observaciones_manuales": [],
        }
    else:
        mem_esc = equipos[nombre_equipo].setdefault("memoria_escenarios", {})
        for esc in ESCENARIOS_NFL:
            mem_esc.setdefault(
                esc,
                {"aciertos": 0, "fallos": 0, "ajuste_confianza": 0.0, "ultima_nota": ""},
            )
        equipos[nombre_equipo].setdefault("observaciones_manuales", [])
    return equipos[nombre_equipo]


def _cargar_tasas_props_nfl(ruta_props=ARCHIVO_PROPS):
    tasas = {}
    if not os.path.exists(ruta_props):
        return tasas
    try:
        df = pd.read_csv(ruta_props, encoding="utf-8-sig")
        if df.empty or "Acierto" not in df.columns:
            return tasas
        df_nfl = df[(df["Liga"].astype(str).str.upper() == "NFL") & (df["Acierto"].notna())]
        for jug, grp in df_nfl.groupby("Jugador"):
            total = len(grp)
            if total >= 2:
                aciertos = int(grp["Acierto"].astype(bool).sum())
                tasas[_norm(str(jug))] = {
                    "tasa": round(aciertos / total, 3),
                    "muestra": total,
                }
    except Exception as e:
        logging.warning(f"Error leyendo historial de props NFL: {e}")
    return tasas


def actualizar_rectangulo_equipos_nfl(
    memoria=None,
    ruta_jugadores=ARCHIVO_JUGADORES_NFL,
    ruta_props=ARCHIVO_PROPS,
):
    if memoria is None:
        memoria = cargar_memoria_equipos_nfl()

    if not os.path.exists(ruta_jugadores):
        logging.warning(f"No existe {ruta_jugadores}; no se pudo actualizar el rectangulo NFL.")
        return memoria

    try:
        df = pd.read_csv(ruta_jugadores, encoding="utf-8-sig")
        if df.empty or "Equipo" not in df.columns or "Categoria" not in df.columns:
            return memoria

        tasas_props = _cargar_tasas_props_nfl(ruta_props)

        for equipo, df_eq in df.groupby("Equipo"):
            equipo_str = str(equipo).strip()
            if not equipo_str:
                continue

            ficha = _inicializar_equipo_nfl(memoria, equipo_str)
            eventos_recientes = df_eq["Event_ID"].astype(str).unique()[:6]
            df_rec = df_eq[df_eq["Event_ID"].astype(str).isin(eventos_recientes)]

            yds_pase_tot = float(df_rec[df_rec["Categoria"] == "passing"]["Yardas"].sum())
            yds_tierra_tot = float(df_rec[df_rec["Categoria"] == "rushing"]["Yardas"].sum())
            total_yds = yds_pase_tot + yds_tierra_tot
            pct_pase = round((yds_pase_tot / total_yds) * 100.0, 1) if total_yds > 0 else 50.0

            if pct_pase >= 68.0:
                estilo = "AEREO"
            elif pct_pase <= 55.0:
                estilo = "TERRESTRE"
            else:
                estilo = "EQUILIBRADO"

            plantilla = []
            qb_top, rb_top, wr_top = "", "", ""

            for cat, rol_lbl, min_yds in (
                ("passing", "QB", 120.0),
                ("rushing", "RB", 25.0),
                ("receiving", "WR/TE", 25.0),
                ("kicking", "K", 0.0),
            ):
                df_cat = df_rec[df_rec["Categoria"] == cat]
                if df_cat.empty:
                    continue

                if cat == "kicking":
                    if "FG_Intentados" not in df_cat.columns:
                        continue
                    grp = df_cat.groupby("Jugador").agg(
                        prom=("FG_Anotados", "mean"),
                        std=("FG_Anotados", lambda s: float(s.std(ddof=0)) if len(s) >= 2 else 0.0),
                        vol=("FG_Intentados", "mean"),
                    ).sort_values("vol", ascending=False)
                    for jug, r in grp.head(1).iterrows():
                        if r["vol"] < 1.2:
                            continue
                        info_p = tasas_props.get(_norm(str(jug)), {})
                        plantilla.append({
                            "jugador": str(jug).strip(),
                            "rol": "K",
                            "categoria": cat,
                            "stat_prom": round(float(r["prom"]), 2),
                            "unidad": "FG",
                            "volumen_prom": round(float(r["vol"]), 1),
                            "consistencia_std": round(float(r["std"]), 2),
                            "tasa_acierto_prop": info_p.get("tasa", None),
                            "muestra_props": info_p.get("muestra", 0),
                        })
                    continue

                col_vol = "Acarreos" if cat == "rushing" else ("Targets" if cat == "receiving" else "TD")
                grp = df_cat.groupby("Jugador").agg(
                    prom=("Yardas", "mean"),
                    std=("Yardas", lambda s: float(s.std(ddof=0)) if len(s) >= 2 else 0.0),
                    vol=(col_vol, "mean"),
                ).sort_values("prom", ascending=False)

                limite = 1 if cat == "passing" else 2
                for idx_j, (jug, r) in enumerate(grp.head(limite).iterrows()):
                    if r["prom"] < min_yds:
                        continue
                    jug_str = str(jug).strip()
                    if idx_j == 0:
                        if cat == "passing":
                            qb_top = jug_str
                        elif cat == "rushing":
                            rb_top = jug_str
                        elif cat == "receiving":
                            wr_top = jug_str

                    info_p = tasas_props.get(_norm(jug_str), {})
                    plantilla.append({
                        "jugador": jug_str,
                        "rol": rol_lbl,
                        "categoria": cat,
                        "stat_prom": round(float(r["prom"]), 1),
                        "unidad": "yds",
                        "volumen_prom": round(float(r["vol"]), 1),
                        "consistencia_std": round(float(r["std"]), 1),
                        "tasa_acierto_prop": info_p.get("tasa", None),
                        "muestra_props": info_p.get("muestra", 0),
                    })

            ficha["plantilla_clave"] = plantilla
            ficha["identidad"] = {
                "qb_principal": qb_top,
                "rb_principal": rb_top,
                "wr_principal": wr_top,
                "estilo_ofensivo": estilo,
                "pct_yardas_pase": pct_pase,
            }

        logging.info(f"Rectangulo NFL actualizado para {len(memoria['equipos'])} equipos.")
    except Exception as e:
        logging.error(f"Error actualizando rectangulo NFL: {e}")

    return memoria


def clasificar_escenario_nfl(margen_proyectado_equipo):
    if margen_proyectado_equipo >= 7.0:
        return "FAV_ALTO_VS_DEBIL"
    if margen_proyectado_equipo >= 3.0:
        return "FAV_MODERADO"
    if margen_proyectado_equipo >= -3.0:
        return "DUELO_PAREJO"
    return "UNDERDOG"


def _recalcular_ajuste_escenario(registro):
    aciertos = int(registro.get("aciertos", 0))
    fallos = int(registro.get("fallos", 0))
    total = aciertos + fallos
    if total < 2:
        return 0.0
    tasa = aciertos / total
    peso_muestra = min(1.0, total / 5.0)
    ajuste = (tasa - 0.60) * 35.0 * peso_muestra
    return round(float(np.clip(ajuste, -15.0, 10.0)), 1)


def ejecutar_post_mortem_escenarios_nfl(memoria=None, ruta_historial=ARCHIVO_HISTORIAL_NFL):
    if memoria is None:
        memoria = cargar_memoria_equipos_nfl()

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
            local = str(row.get("home_team", "")).strip()
            visitante = str(row.get("away_team", "")).strip()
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
            ganador_real = local if real_l > real_v else (visitante if real_v > real_l else "EMPATE")

            for equipo, margen_proy, margen_real in (
                (local, margen_proy_loc, margen_real_loc),
                (visitante, -margen_proy_loc, -margen_real_loc),
            ):
                ficha = _inicializar_equipo_nfl(memoria, equipo)
                escenario = clasificar_escenario_nfl(margen_proy)
                reg = ficha["memoria_escenarios"][escenario]

                if escenario == "FAV_ALTO_VS_DEBIL":
                    cumplio = margen_real >= 4.0
                elif escenario == "FAV_MODERADO":
                    cumplio = margen_real > 0
                elif escenario == "DUELO_PAREJO":
                    cumplio = (pred_ganador == ganador_real) if pred_ganador == equipo else (margen_real > -3.5)
                else:
                    cumplio = margen_real >= (margen_proy + 1.5)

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
            logging.info(f"Post-Mortem NFL actualizado: {nuevos_auditados} juegos nuevos procesados.")
    except Exception as e:
        logging.error(f"Error en Post-Mortem NFL: {e}")

    return memoria


def agregar_observacion_manual_nfl(equipo, escenario, observacion, ajuste_extra=0.0, ruta=ARCHIVO_MEMORIA_NFL):
    memoria = cargar_memoria_equipos_nfl(ruta)
    ficha = _inicializar_equipo_nfl(memoria, equipo)
    ficha["observaciones_manuales"].append({
        "fecha": _hoy_mx(),
        "escenario": escenario,
        "observacion": observacion,
        "ajuste_extra": float(np.clip(ajuste_extra, -15.0, 15.0)),
    })
    guardar_memoria_equipos_nfl(memoria, ruta)
    return memoria


def obtener_ajuste_memoria_partido_nfl(memoria, equipo, margen_proyectado_equipo):
    if not memoria or "equipos" not in memoria:
        return 0.0, ""

    ficha = memoria["equipos"].get(equipo)
    if not ficha:
        return 0.0, ""

    escenario = clasificar_escenario_nfl(margen_proyectado_equipo)
    reg = ficha.get("memoria_escenarios", {}).get(escenario, {})
    ajuste = float(reg.get("ajuste_confianza", 0.0))
    notas = []

    if ajuste != 0.0:
        notas.append(f"Memoria {equipo} ({escenario}): {ajuste:+.1f} pts")

    for obs in ficha.get("observaciones_manuales", []):
        if obs.get("escenario") in (escenario, "TODOS"):
            ajuste += float(obs.get("ajuste_extra", 0.0))
            notas.append(f"Nota manual: {obs.get('observacion', '')}")

    ajuste = round(float(np.clip(ajuste, -20.0, 15.0)), 1)
    return ajuste, " | ".join(notas)


def obtener_perfil_jugador_memoria_nfl(memoria, equipo, jugador):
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


def sincronizar_memoria_nfl():
    memoria = cargar_memoria_equipos_nfl()
    memoria = actualizar_rectangulo_equipos_nfl(memoria)
    memoria = ejecutar_post_mortem_escenarios_nfl(memoria)
    guardar_memoria_equipos_nfl(memoria)
    return memoria


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    sincronizar_memoria_nfl()
