from datetime import datetime, timedelta, timezone
import logging
import os
import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

ARCHIVO_JUGADORES_NFL = "jugadores_nfl_stats.csv"
ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"

ESTADIOS_TECHADOS = {
    "Falcons", "Saints", "Vikings", "Lions", "Cowboys",
    "Texans", "Colts", "Cardinals", "Rams", "Chargers", "Raiders"
}


def pedido_espn(url, timeout=10, max_retries=3):
    for _ in range(max_retries):
        try:
            resp = requests.get(url, timeout=timeout)
            if resp.status_code == 200:
                return resp
        except Exception:
            pass
    return None


def _parse_int(valor):
    try:
        return int(float(str(valor).split("/")[0].strip()))
    except Exception:
        return 0


def _parse_fraccion(valor):
    try:
        partes = str(valor).split("/")
        if len(partes) == 2:
            return int(float(partes[0].strip())), int(float(partes[1].strip()))
        return int(float(partes[0].strip())), 0
    except Exception:
        return 0, 0


def sincronizar_jugadores_nfl(dias_atras=35):
    """
    Escanea partidos TERMINADOS de la NFL en los últimos `dias_atras`
    y guarda/actualiza `jugadores_nfl_stats.csv` con yardas, TDs, acarreos,
    targets, goles de campo (FG), Rival, Es_Techado y Clima.
    """
    logging.info(f"🏈 Sincronizando estadísticas reales de jugadores NFL (últimos {dias_atras} días)...")
    tz_mexico = timezone(timedelta(hours=-6))
    hoy = datetime.now(tz_mexico).date()

    df_existente = pd.DataFrame()
    eventos_procesados = set()
    if os.path.exists(ARCHIVO_JUGADORES_NFL):
        try:
            df_existente = pd.read_csv(ARCHIVO_JUGADORES_NFL, encoding="utf-8-sig")
            if (
                not df_existente.empty
                and "Event_ID" in df_existente.columns
                and "FG_Anotados" in df_existente.columns
                and "Es_Techado" in df_existente.columns
                and "Rival" in df_existente.columns
            ):
                eventos_procesados = set(df_existente["Event_ID"].astype(str).unique())
            else:
                # Si faltan las nuevas columnas, reconstruye los últimos 35 días automáticamente
                df_existente = pd.DataFrame()
        except Exception as e:
            logging.warning(f"No se pudo leer {ARCHIVO_JUGADORES_NFL}: {e}")

    nuevos_registros = []

    for d in range(1, dias_atras + 1):
        fecha_dt = hoy - timedelta(days=d)
        fecha_api = fecha_dt.strftime("%Y%m%d")
        fecha_iso = fecha_dt.strftime("%Y-%m-%d")

        resp = pedido_espn(f"{ESPN_BASE}/scoreboard?dates={fecha_api}")
        if not resp:
            continue

        for event in resp.json().get("events", []):
            event_id = str(event.get("id", ""))
            if not event_id or event_id in eventos_procesados:
                continue

            comps = event.get("competitions", [])
            if not comps:
                continue

            comp0 = comps[0]
            if not comp0.get("status", {}).get("type", {}).get("completed", False):
                continue

            # Identificar local y visitante para asignar Rival y estadio techado
            local_team, visita_team = "", ""
            for c in comp0.get("competitors", []):
                nombre_eq = c.get("team", {}).get("name", "")
                if c.get("homeAway") == "home":
                    local_team = nombre_eq
                else:
                    visita_team = nombre_eq

            sum_resp = pedido_espn(f"{ESPN_BASE}/summary?event={event_id}")
            if not sum_resp:
                continue

            sum_json = sum_resp.json()
            game_info = sum_json.get("gameInfo", {}) or {}
            venue_comp = comp0.get("venue", {}) or {}
            venue_sum = game_info.get("venue", {}) or {}
            weather_ev = event.get("weather", {}) or {}
            weather_sum = game_info.get("weather", {}) or {}

            clima_desc = str(
                weather_sum.get("displayValue") or weather_ev.get("displayValue") or ""
            ).strip()
            clima_low = clima_desc.lower()

            es_techado = bool(
                venue_comp.get("indoor", False)
                or venue_sum.get("indoor", False)
                or "indoor" in clima_low
                or "dome" in clima_low
                or local_team in ESTADIOS_TECHADOS
            )
            if es_techado and not clima_desc:
                clima_desc = "Domo / Techado"

            boxscore = sum_json.get("boxscore", {})
            for team_block in boxscore.get("players", []):
                equipo = team_block.get("team", {}).get("name", "NFL")
                if equipo == local_team and visita_team:
                    rival = visita_team
                elif equipo == visita_team and local_team:
                    rival = local_team
                else:
                    rival = "N/D"

                for stat_group in team_block.get("statistics", []):
                    categoria = stat_group.get("name", "").lower()
                    if categoria not in ("passing", "rushing", "receiving", "kicking"):
                        continue

                    labels = [lbl.upper() for lbl in stat_group.get("labels", [])]
                    idx_yds = labels.index("YDS") if "YDS" in labels else -1
                    idx_td = labels.index("TD") if "TD" in labels else -1
                    idx_car = labels.index("CAR") if "CAR" in labels else -1
                    idx_rec = labels.index("REC") if "REC" in labels else -1
                    idx_tgts = labels.index("TGTS") if "TGTS" in labels else -1
                    idx_fg = labels.index("FG") if "FG" in labels else -1
                    idx_xp = labels.index("XP") if "XP" in labels else -1

                    for athlete_entry in stat_group.get("athletes", []):
                        athlete = athlete_entry.get("athlete", {})
                        jugador = athlete.get("displayName", "").strip()
                        stats = athlete_entry.get("stats", [])
                        if not jugador or not stats:
                            continue

                        yds = _parse_int(stats[idx_yds]) if idx_yds >= 0 and len(stats) > idx_yds else 0
                        td = _parse_int(stats[idx_td]) if idx_td >= 0 and len(stats) > idx_td else 0
                        car = _parse_int(stats[idx_car]) if idx_car >= 0 and len(stats) > idx_car else 0
                        rec = _parse_int(stats[idx_rec]) if idx_rec >= 0 and len(stats) > idx_rec else 0
                        tgts = _parse_int(stats[idx_tgts]) if idx_tgts >= 0 and len(stats) > idx_tgts else 0
                        fg_anot, fg_int = _parse_fraccion(stats[idx_fg]) if idx_fg >= 0 and len(stats) > idx_fg else (0, 0)
                        xp_anot, _ = _parse_fraccion(stats[idx_xp]) if idx_xp >= 0 and len(stats) > idx_xp else (0, 0)

                        if yds == 0 and td == 0 and car == 0 and tgts == 0 and fg_int == 0 and xp_anot == 0:
                            continue

                        nuevos_registros.append({
                            "Event_ID": event_id,
                            "Fecha": fecha_iso,
                            "Equipo": equipo,
                            "Rival": rival,
                            "Es_Techado": es_techado,
                            "Clima": clima_desc,
                            "Jugador": jugador,
                            "Categoria": categoria,
                            "Yardas": yds,
                            "TD": td,
                            "Acarreos": car,
                            "Recepciones": rec,
                            "Targets": tgts,
                            "FG_Anotados": fg_anot,
                            "FG_Intentados": fg_int,
                            "XP_Anotados": xp_anot,
                        })

            eventos_procesados.add(event_id)

    if nuevos_registros:
        df_nuevo = pd.DataFrame(nuevos_registros)
        if not df_existente.empty:
            df_final = pd.concat([df_existente, df_nuevo], ignore_index=True)
            df_final = df_final.drop_duplicates(
                subset=["Event_ID", "Equipo", "Jugador", "Categoria"], keep="last"
            )
        else:
            df_final = df_nuevo

        df_final = df_final.sort_values(
            by=["Fecha", "Equipo", "Categoria", "Yardas"], ascending=[False, True, True, False]
        )
        df_final.to_csv(ARCHIVO_JUGADORES_NFL, index=False, encoding="utf-8-sig")
        logging.info(f"✅ {ARCHIVO_JUGADORES_NFL} actualizado: {len(nuevos_registros)} registros nuevos (Total: {len(df_final)}).")
    else:
        logging.info("ℹ️ No hubo partidos NFL terminados nuevos por agregar.")


if __name__ == "__main__":
    sincronizar_jugadores_nfl(dias_atras=35)
