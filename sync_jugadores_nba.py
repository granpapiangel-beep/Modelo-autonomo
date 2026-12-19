from datetime import datetime, timedelta, timezone
import logging
import os
import unicodedata
import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

ARCHIVO_JUGADORES_NBA = "jugadores_nba_stats.csv"
ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"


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
        s = str(valor).strip()
        if not s or s == "--" or s == "-":
            return 0
        return int(float(s.split(":")[0]))
    except Exception:
        return 0


def sincronizar_jugadores_nba(dias_atras=25):
    """
    Escanea partidos TERMINADOS de la NBA en los últimos `dias_atras`
    y guarda/actualiza `jugadores_nba_stats.csv` con MIN, PTS, REB, AST y PRA.
    """
    logging.info(f"🏀 Sincronizando estadísticas avanzadas de jugadores NBA (últimos {dias_atras} días)...")
    tz_mexico = timezone(timedelta(hours=-6))
    hoy = datetime.now(tz_mexico).date()

    df_existente = pd.DataFrame()
    eventos_procesados = set()
    if os.path.exists(ARCHIVO_JUGADORES_NBA):
        try:
            df_existente = pd.read_csv(ARCHIVO_JUGADORES_NBA, encoding="utf-8-sig")
            if not df_existente.empty and "Event_ID" in df_existente.columns and "PRA" in df_existente.columns:
                eventos_procesados = set(df_existente["Event_ID"].astype(str).unique())
            else:
                df_existente = pd.DataFrame()
        except Exception as e:
            logging.warning(f"No se pudo leer {ARCHIVO_JUGADORES_NBA}: {e}")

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
            if not comps or not comps[0].get("status", {}).get("type", {}).get("completed", False):
                continue

            sum_resp = pedido_espn(f"{ESPN_BASE}/summary?event={event_id}")
            if not sum_resp:
                continue

            boxscore = sum_resp.json().get("boxscore", {})
            for team_block in boxscore.get("players", []):
                equipo = team_block.get("team", {}).get("name", "NBA")
                stats_list = team_block.get("statistics", [])
                if not stats_list:
                    continue

                labels = [str(lbl).upper() for lbl in stats_list[0].get("labels", [])]
                idx_min = labels.index("MIN") if "MIN" in labels else -1
                idx_pts = labels.index("PTS") if "PTS" in labels else -1
                idx_reb = labels.index("REB") if "REB" in labels else -1
                idx_ast = labels.index("AST") if "AST" in labels else -1

                for athlete_entry in stats_list[0].get("athletes", []):
                    athlete = athlete_entry.get("athlete", {})
                    jugador = str(athlete.get("displayName", "")).strip()
                    posicion = str(athlete.get("position", {}).get("abbreviation", "N/A")).upper()
                    stats = athlete_entry.get("stats", [])
                    if not jugador or not stats:
                        continue

                    minutos = _parse_int(stats[idx_min]) if idx_min >= 0 and len(stats) > idx_min else 0
                    if minutos <= 0:
                        continue

                    pts = _parse_int(stats[idx_pts]) if idx_pts >= 0 and len(stats) > idx_pts else 0
                    reb = _parse_int(stats[idx_reb]) if idx_reb >= 0 and len(stats) > idx_reb else 0
                    ast = _parse_int(stats[idx_ast]) if idx_ast >= 0 and len(stats) > idx_ast else 0
                    pra = pts + reb + ast

                    nuevos_registros.append({
                        "Event_ID": event_id,
                        "Fecha": fecha_iso,
                        "Equipo": equipo,
                        "Jugador": jugador,
                        "Posicion": posicion,
                        "MIN": minutos,
                        "PTS": pts,
                        "REB": reb,
                        "AST": ast,
                        "PRA": pra,
                    })

            eventos_procesados.add(event_id)

    if nuevos_registros:
        df_nuevo = pd.DataFrame(nuevos_registros)
        if not df_existente.empty:
            df_final = pd.concat([df_existente, df_nuevo], ignore_index=True)
            df_final = df_final.drop_duplicates(subset=["Event_ID", "Equipo", "Jugador"], keep="last")
        else:
            df_final = df_nuevo

        df_final = df_final.sort_values(by=["Fecha", "Equipo", "MIN"], ascending=[False, True, False])
        df_final.to_csv(ARCHIVO_JUGADORES_NBA, index=False, encoding="utf-8-sig")
        logging.info(f"✅ {ARCHIVO_JUGADORES_NBA} actualizado: {len(nuevos_registros)} registros nuevos (Total: {len(df_final)}).")
    else:
        logging.info("ℹ️ No hubo partidos NBA terminados nuevos por agregar.")


if __name__ == "__main__":
    sincronizar_jugadores_nba(dias_atras=25)
