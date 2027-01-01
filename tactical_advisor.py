from __future__ import annotations

import base64
import io
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image

from memoria_equipos_nba import cargar_memoria_equipos, obtener_perfil_jugador_memoria

_HISTORIAL_FILE = Path(__file__).resolve().with_name("historial_evaluaciones_nba.csv")
_JUGADORES_NBA_FILE = Path(__file__).resolve().with_name("jugadores_nba_stats.csv")

_GEMINI_VISION_MODELOS = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
)

_SINONIMOS_BOLETO: dict[str, tuple[str, ...]] = {
    "bulls": ("bulls", "chicago", "toros", "chi"),
    "nuggets": ("nuggets", "denver", "pepitas", "den"),
    "lakers": ("lakers", "los angeles lakers", "la lakers", "lal"),
    "clippers": ("clippers", "la clippers", "los angeles clippers", "lac"),
    "warriors": ("warriors", "golden state", "guerreros", "gsw"),
    "kings": ("kings", "sacramento", "reyes", "sac"),
    "suns": ("suns", "phoenix", "soles", "phx"),
    "mavericks": ("mavericks", "dallas", "mavs", "dal"),
    "spurs": ("spurs", "san antonio", "espuelas", "sas"),
    "rockets": ("rockets", "houston", "cohetes", "hou"),
    "thunder": ("thunder", "oklahoma", "okc", "trueno"),
    "timberwolves": ("timberwolves", "minnesota", "wolves", "lobos", "min"),
    "jazz": ("jazz", "utah", "uta"),
    "trail blazers": ("trail blazers", "blazers", "portland", "por"),
    "grizzlies": ("grizzlies", "memphis", "osos", "mem"),
    "pelicans": ("pelicans", "new orleans", "nueva orleans", "pelicanos", "nop"),
    "celtics": ("celtics", "boston", "bos"),
    "nets": ("nets", "brooklyn", "bkn"),
    "knicks": ("knicks", "new york", "nueva york", "nyk"),
    "76ers": ("76ers", "sixers", "philadelphia", "filadelfia", "phi"),
    "raptors": ("raptors", "toronto", "tor"),
    "bucks": ("bucks", "milwaukee", "ciervos", "mil"),
    "cavaliers": ("cavaliers", "cleveland", "cavs", "cle"),
    "pacers": ("pacers", "indiana", "ind"),
    "pistons": ("pistons", "detroit", "pistones", "det"),
    "heat": ("heat", "miami", "calor", "mia"),
    "magic": ("magic", "orlando", "magia", "orl"),
    "hawks": ("hawks", "atlanta", "halcones", "atl"),
    "hornets": ("hornets", "charlotte", "avispones", "cha"),
    "wizards": ("wizards", "washington", "magos", "was"),
}


def _obtener_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return ""


def _norm(texto: Any) -> str:
    if texto is None:
        return ""
    s = unicodedata.normalize("NFKD", str(texto))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _numero(valor: Any, defecto: float = float("nan")) -> float:
    try:
        if valor is None or pd.isna(valor):
            return defecto
        numero = float(str(valor).strip().replace(",", "."))
        return numero if np.isfinite(numero) else defecto
    except (TypeError, ValueError, OverflowError):
        return defecto


def _variantes_equipo(equipo: str) -> tuple[str, ...]:
    eq_norm = _norm(equipo)
    if not eq_norm:
        return ()
    for clave, variantes in _SINONIMOS_BOLETO.items():
        if clave in eq_norm or eq_norm in clave:
            return variantes
    return (eq_norm,)


def _equipo_en_texto(equipo: str, texto_norm: str, texto_raw: str = "") -> bool:
    if not texto_norm:
        return False
    for variante in _variantes_equipo(equipo):
        if len(variante) >= 4 and variante in texto_norm:
            return True
    if texto_raw:
        raw_limpio = re.sub(
            r"\b(BALANCE|DISPONIBLE|MONTO|MOMIO|GANANCIA|RECOMPENSA|ASCENSO|SELECCIONES|VER|TODOS|ACEPTAR|SIEMPRE|CAMBIO|TICKET|DESLIZA|JUGAR|SPREAD|PUNTOS|TOTALES|MAS|MENOS|OVER|UNDER|HOY|SGP|PRA|PTS|REB|AST|PLAYER|PROP)\b",
            "",
            texto_raw,
        )
        for variante in _variantes_equipo(equipo):
            if len(variante) == 3:
                sigla = variante.upper()
                if re.search(rf"(?<![A-Z]){sigla}(?![A-Z])", raw_limpio):
                    return True
    return False


def construir_parley_seguro(
    matchups: pd.DataFrame,
    max_picks: int = 3,
    historico: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    del historico
    if max_picks <= 0 or matchups.empty:
        return []

    candidatos_tier_a: list[dict[str, Any]] = []
    candidatos_tier_b: list[dict[str, Any]] = []

    for _, row in matchups.iterrows():
        local = str(row.get("Local", "")).strip()
        visitante = str(row.get("Visitante", "")).strip()
        partido = f"{local} vs {visitante}"
        semaforo = str(row.get("Semaforo_Ganador", "")).upper()

        if "ROJO" in semaforo:
            continue

        pick = str(row.get("Parley_Pick", "")).strip()
        prob = _numero(row.get("Parley_Prob"), 0.0)
        score_raw = _numero(row.get("Parley_Score"), float("nan"))
        score_efectivo = score_raw if np.isfinite(score_raw) and score_raw > 0 else prob
        tipo = str(row.get("Parley_Tipo", "")).strip()
        detalle = str(row.get("Parley_Detalle", "")).strip()

        if not pick or score_efectivo < 74.0:
            continue

        tipo_low = tipo.lower()
        if "moneyline" in tipo_low or "(ml)" in pick.lower():
            mercado = "ML"
        elif "prop" in tipo_low:
            mercado = "PROP"
        elif "total" in tipo_low or "altas" in pick.lower() or "bajas" in pick.lower():
            mercado = "TOTAL"
        else:
            mercado = "SPREAD"

        es_tier_a = score_efectivo >= 80.0 or "VERDE" in semaforo
        etiqueta_tier = "Tier A" if es_tier_a else "Tier B"

        item = {
            "partido": partido,
            "seleccion": f"{pick} ({tipo})" if tipo else pick,
            "confianza": round(prob, 1),
            "score_memoria": round(score_efectivo, 1),
            "tier": etiqueta_tier,
            "tipo": f"{etiqueta_tier} · {tipo}" if tipo else etiqueta_tier,
            "mercado": mercado,
            "razon": detalle,
            "score": score_efectivo + (2.0 if mercado == "ML" else 0.0),
        }

        if es_tier_a:
            candidatos_tier_a.append(item)
        else:
            candidatos_tier_b.append(item)

    candidatos_tier_a.sort(key=lambda item: item["score"], reverse=True)
    candidatos_tier_b.sort(key=lambda item: item["score"], reverse=True)

    parley: list[dict[str, Any]] = []
    partidos_usados: set[str] = set()

    for item in candidatos_tier_a:
        if item["partido"] in partidos_usados:
            continue
        parley.append(item)
        partidos_usados.add(item["partido"])
        if len(parley) >= max_picks:
            return parley

    if len(parley) < min(2, max_picks):
        for item in candidatos_tier_b:
            if item["partido"] in partidos_usados:
                continue
            parley.append(item)
            partidos_usados.add(item["partido"])
            if len(parley) >= min(2, max_picks):
                break

    return parley


@st.cache_resource(show_spinner=False)
def _cargar_lector_ocr():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def _extraer_con_gemini_vision(img: Image.Image, api_key: str) -> str:
    """Lee la captura del boleto (incluyendo Player Props con flechas ↑/↓) usando Gemini Vision."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    prompt = (
        "Extrae TODAS Y CADA UNA de las selecciones de apuestas de esta captura de parley NBA "
        "(incluyendo Player Props de jugadores, Totales, Spreads y Moneylines). "
        "Si ves una flecha hacia arriba (↑) es 'Más'; si ves una flecha hacia abajo (↓) es 'Menos'.\n"
        "Usa EXACTAMENTE uno de estos dos formatos por línea (sin encabezados ni texto extra):\n"
        "1) Si es apuesta de JUGADOR (Player Prop):\n"
        "PARTIDO | PLAYER_PROP | NOMBRE_JUGADOR | MERCADO (PTS/REB/AST/PRA) | Más/Menos LINEA\n"
        "Ejemplo:\n"
        "MIA vs OKC | PLAYER_PROP | Shai Gilgeous-Alexander | PRA | Más 42.5\n"
        "MIA vs OKC | PLAYER_PROP | Giannis Antetokounmpo | PRA | Menos 43.5\n"
        "2) Si es apuesta de EQUIPO o PARTIDO:\n"
        "PARTIDO | TIPO (SPREAD / TEAM_TOTAL / TOTAL_PARTIDO / MONEYLINE) | SELECCION_Y_LINEA\n"
        "Ejemplo:\n"
        "BOS vs DET | TOTAL_PARTIDO | Menos 209.5\n"
        "BOS vs DET | SPREAD | Boston Celtics +1.5"
    )

    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
            ]
        }],
        "generationConfig": {"temperature": 0.0},
    }

    for modelo in _GEMINI_VISION_MODELOS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{modelo}:generateContent?key={api_key}"
        for intento in range(2):
            try:
                resp = requests.post(url, json=payload, timeout=20)
                if resp.status_code == 200:
                    data = resp.json()
                    return data["candidates"][0]["content"]["parts"][0]["text"].strip()
                if resp.status_code in (429, 500, 502, 503, 504):
                    if intento == 0:
                        time.sleep(1.5)
                        continue
                    break
                if resp.status_code == 404:
                    break
                return ""
            except requests.RequestException:
                if intento == 0:
                    time.sleep(1.5)
                    continue
                break
    return ""


def extraer_texto_captura(imagen_file) -> str:
    img = Image.open(imagen_file).convert("RGB")
    if max(img.size) > 1100:
        img.thumbnail((1100, 1100), Image.Resampling.LANCZOS)

    api_key = _obtener_api_key()
    if api_key:
        try:
            texto_vision = _extraer_con_gemini_vision(img, api_key)
            if texto_vision:
                return texto_vision
        except Exception:
            pass

    img_np = np.array(img)
    engine = _cargar_lector_ocr()
    resultados, _ = engine(img_np)
    if not resultados:
        return ""
    lineas = [str(item[1]).strip() for item in resultados if len(item) >= 2 and str(item[1]).strip()]
    return "\n".join(lineas)


def _cargar_df_jugadores_nba() -> pd.DataFrame:
    rutas_posibles = [
        _JUGADORES_NBA_FILE,
        Path("jugadores_nba_stats.csv"),
        Path(__file__).resolve().parent.parent / "jugadores_nba_stats.csv",
    ]
    for ruta in rutas_posibles:
        if ruta.is_file():
            try:
                df = pd.read_csv(ruta, encoding="utf-8-sig")
                if df.empty:
                    continue
                df.columns = [str(c).strip() for c in df.columns]
                for col in ("PTS", "REB", "AST", "PRA", "MIN"):
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                if "PRA" not in df.columns and {"PTS", "REB", "AST"}.issubset(df.columns):
                    df["PRA"] = df["PTS"].fillna(0) + df["REB"].fillna(0) + df["AST"].fillna(0)
                return df
            except Exception:
                continue
    return pd.DataFrame()


def _evaluar_player_prop_captura(
    jugador_raw: str,
    mercado_raw: str,
    seleccion_raw: str,
    df_jugadores: pd.DataFrame,
    memoria_equipos: dict[str, Any] | None,
    bajas: list[str],
) -> tuple[str, str]:
    sel_n = _norm(seleccion_raw)
    es_menos = bool(re.search(r"\b(menos|under)\b", sel_n)) or ("↓" in seleccion_raw)
    direccion = "Menos" if es_menos else "Más"

    m_num = re.search(r"(\d+(?:[.,]\d+)?)", seleccion_raw)
    linea = _numero(m_num.group(1)) if m_num else float("nan")

    merc_u = mercado_raw.upper().strip()
    if "PRA" in merc_u or ("PUNTO" in merc_u and "REBOTE" in merc_u):
        col_stat = "PRA"
    elif "REB" in merc_u:
        col_stat = "REB"
    elif "AST" in merc_u or "ASIST" in merc_u:
        col_stat = "AST"
    else:
        col_stat = "PTS"

    if not np.isfinite(linea):
        return "AJUSTAR LÍNEA", f"Prop {jugador_raw} ({col_stat}) · No se detectó la línea numérica."

    jug_n = _norm(jugador_raw)
    for b in bajas:
        if jug_n and jug_n in _norm(b) and "OUT" in b.upper():
            return "QUITAR", f"{jugador_raw} {direccion} {linea} {col_stat} · ⚠️ Reportado OUT en lesiones."

    if df_jugadores.empty or col_stat not in df_jugadores.columns:
        return "AJUSTAR LÍNEA", f"{jugador_raw} {direccion} {linea} {col_stat} · Sin base de jugadores disponible."

    df_j = df_jugadores[
        df_jugadores["Jugador"].apply(lambda x: jug_n in _norm(str(x)) or _norm(str(x)) in jug_n)
    ].copy()
    if "MIN" in df_j.columns:
        df_j = df_j[df_j["MIN"].fillna(0) >= 16]
    df_j = df_j[df_j[col_stat].notna()].head(8)

    if len(df_j) < 3:
        return "AJUSTAR LÍNEA", f"{jugador_raw} {direccion} {linea} {col_stat} · Pocos juegos recientes ({len(df_j)}) para validar patrón."

    vals = df_j[col_stat].astype(float).tolist()
    prom = float(np.mean(vals))
    mediana = float(np.median(vals))
    hits = sum(1 for v in vals if (v < linea if es_menos else v > linea))
    hit_rate = hits / len(vals)
    margen = (linea - prom) if es_menos else (prom - linea)

    equipo_jug = str(df_j.iloc[0].get("Equipo", ""))
    nota_mem = ""
    perfil = obtener_perfil_jugador_memoria(memoria_equipos, equipo_jug, jugador_raw)
    if perfil and perfil.get("tasa_acierto_prop") is not None and perfil.get("muestra_props", 0) >= 3:
        nota_mem = f" · 🧠 Hist {perfil['tasa_acierto_prop']*100:.0f}% ({perfil['muestra_props']})"

    resumen = (
        f"Prop {jugador_raw} {direccion} {linea:.1f} {col_stat} · "
        f"Patrón {hits}/{len(vals)} ({hit_rate*100:.0f}%) · Prom {prom:.1f} / Med {mediana:.1f}{nota_mem}"
    )

    if hit_rate >= 0.75 and margen >= 1.5:
        return "CONSERVAR", resumen
    if hit_rate >= 0.60 and margen >= -0.5:
        sugerida = round(mediana - 1.5, 1) if not es_menos else round(mediana + 1.5, 1)
        return "AJUSTAR LÍNEA", f"{resumen} · Línea justa, mejor {direccion} {sugerida:.1f}"
    return "QUITAR", f"{resumen} · En contra de la tendencia reciente ({margen:+.1f} vs línea)"


def _analizar_bloque_apuesta(
    bloque_lineas: list[str],
    local: str,
    visitante: str,
    ganador: str,
    prob: float,
    linea_total: float,
    sim_total: float,
    proy_local: float,
    proy_visita: float,
    bajas: list[str],
    df_jugadores: pd.DataFrame | None = None,
    memoria_equipos: dict[str, Any] | None = None,
) -> tuple[str, str]:
    texto_bloque = " | ".join(bloque_lineas)
    bn = _norm(texto_bloque)

    partes = [p.strip() for p in texto_bloque.split("|") if p.strip()]
    parte_tipo = _norm(partes[1]) if len(partes) >= 3 else bn

    if "player prop" in parte_tipo and len(partes) >= 5:
        return _evaluar_player_prop_captura(
            jugador_raw=partes[2],
            mercado_raw=partes[3],
            seleccion_raw=partes[4],
            df_jugadores=df_jugadores if df_jugadores is not None else pd.DataFrame(),
            memoria_equipos=memoria_equipos,
            bajas=bajas,
        )

    parte_eval = partes[-1] if partes else texto_bloque
    pn = _norm(parte_eval)

    tiene_loc = any(v in pn for v in _variantes_equipo(local) if len(v) >= 4)
    tiene_vis = any(v in pn for v in _variantes_equipo(visitante) if len(v) >= 4)
    if not tiene_loc and not tiene_vis:
        tiene_loc = any(v in bn for v in _variantes_equipo(local) if len(v) >= 4)
        tiene_vis = any(v in bn for v in _variantes_equipo(visitante) if len(v) >= 4)

    equipo_objetivo = local if (tiene_loc and not tiene_vis) else (visitante if (tiene_vis and not tiene_loc) else "")

    es_spread = (
        "spread" in parte_tipo
        or "handicap" in parte_tipo
        or bool(re.search(r"[+-]\d+(?:[.,]\d+)?", parte_eval))
    )
    es_mas = bool(re.search(r"\b(mas|over)\b|\+", pn)) and not es_spread
    es_menos = bool(re.search(r"\b(menos|under)\b", pn))

    valor_linea = float("nan")
    for l_txt in ([parte_eval] + bloque_lineas):
        if re.search(r"\d+\s*h\s*[:]\s*\d+|\d+\.\d+\s*x|\$|hoy\s*\(", l_txt.lower()):
            continue
        m_num = re.search(r"([+-]?\d+(?:[.,]\d+)?)", l_txt)
        if m_num:
            cand = _numero(m_num.group(1))
            if np.isfinite(cand) and cand != 0:
                valor_linea = cand
                break

    alerta_baja = f" · ⚠️ Bajas: {', '.join(bajas)}" if bajas else ""

    if np.isfinite(valor_linea) and 75.0 <= abs(valor_linea) <= 155.0 and (es_mas or es_menos or "team total" in parte_tipo or "puntos totales" in bn):
        linea_eq = abs(valor_linea)
        eq_eval = equipo_objetivo or local
        proy_eq = proy_local if eq_eval == local else proy_visita
        if not np.isfinite(proy_eq):
            proy_eq = sim_total / 2.0 if np.isfinite(sim_total) else linea_eq

        direccion = "Menos" if es_menos else "Más"
        margen = (proy_eq - linea_eq) if direccion == "Más" else (linea_eq - proy_eq)

        if margen >= 3.5:
            return "CONSERVAR", f"{eq_eval} {direccion} {linea_eq:.1f} · Proyección: {proy_eq:.1f} pts (+{margen:.1f} de colchón){alerta_baja}"
        elif margen >= -1.5:
            rec_segura = round(proy_eq - 2.5, 1) if direccion == "Más" else round(proy_eq + 2.5, 1)
            return "AJUSTAR LÍNEA", f"{eq_eval} {direccion} {linea_eq:.1f} muy justo (Proy: {proy_eq:.1f} pts). Bajar a {direccion} {rec_segura:.1f}{alerta_baja}"
        else:
            return "QUITAR", f"{eq_eval} {direccion} {linea_eq:.1f} en contra del modelo (Proy: {proy_eq:.1f} pts, {margen:+.1f} pts){alerta_baja}"

    if np.isfinite(valor_linea) and 170.0 <= abs(valor_linea) <= 275.0:
        linea_p = abs(valor_linea)
        direccion = "Menos" if es_menos else "Más"
        proy_p = sim_total if np.isfinite(sim_total) else linea_total
        if not np.isfinite(proy_p):
            return "AJUSTAR LÍNEA", f"Total {direccion} {linea_p:.1f} · Sin proyección disponible{alerta_baja}"

        margen = (proy_p - linea_p) if direccion == "Más" else (linea_p - proy_p)
        if margen >= 4.5:
            return "CONSERVAR", f"Total {direccion} {linea_p:.1f} · Proyección: {proy_p:.1f} pts (+{margen:.1f} de ventaja){alerta_baja}"
        elif margen >= -1.5:
            rec_p = round(proy_p - 3.0, 1) if direccion == "Más" else round(proy_p + 3.0, 1)
            return "AJUSTAR LÍNEA", f"Total {direccion} {linea_p:.1f} muy cerrado (Proy: {proy_p:.1f} pts). Mejor {direccion} {rec_p:.1f}{alerta_baja}"
        else:
            return "QUITAR", f"Total {direccion} {linea_p:.1f} va contra proyección ({proy_p:.1f} pts){alerta_baja}"

    if np.isfinite(valor_linea) and 0.5 <= abs(valor_linea) <= 35.0 and es_spread:
        eq_eval = equipo_objetivo or ganador
        proy_eq = proy_local if eq_eval == local else proy_visita
        proy_riv = proy_visita if eq_eval == local else proy_local
        margen_eq = (proy_eq - proy_riv) if (np.isfinite(proy_eq) and np.isfinite(proy_riv)) else (4.0 if eq_eval == ganador else -4.0)
        colchon = margen_eq + valor_linea

        if colchon >= 3.5:
            return "CONSERVAR", f"Hándicap {eq_eval} ({valor_linea:+.1f}) · Margen proyectado {margen_eq:+.1f} (+{colchon:.1f} pts de colchón){alerta_baja}"
        elif colchon >= -1.0:
            return "AJUSTAR LÍNEA", f"Hándicap {eq_eval} ({valor_linea:+.1f}) cerrado · Margen proyectado {margen_eq:+.1f} (subir +2.5 pts al hándicap){alerta_baja}"
        else:
            return "QUITAR", f"Hándicap {eq_eval} ({valor_linea:+.1f}) sin margen (Modelo ve {margen_eq:+.1f} pts){alerta_baja}"

    eq_eval = equipo_objetivo or ganador
    es_fav_modelo = eq_eval == ganador
    if es_fav_modelo and np.isfinite(prob) and prob >= 64.0:
        return "CONSERVAR", f"{eq_eval} ML · Favorito sólido del modelo ({prob:.1f}%){alerta_baja}"
    elif es_fav_modelo and np.isfinite(prob) and prob >= 56.0:
        return "AJUSTAR LÍNEA", f"{eq_eval} ML cerrado ({prob:.1f}%) · Mejor tomar hándicap positivo (+3.5/+4.5){alerta_baja}"
    else:
        return "QUITAR", f"{eq_eval} ML · Modelo favorece a {ganador} ({prob:.1f}%){alerta_baja}"


def auditar_parley_desde_texto(
    texto_ocr: str,
    matchups: pd.DataFrame,
    alertas_lesiones: list[dict[str, Any]],
    historico: pd.DataFrame | None = None,
) -> list[dict[str, str]]:
    """Audita CADA selección del boleto por separado (incluyendo Player Props y múltiples picks SGP)."""
    del historico
    texto_norm = _norm(texto_ocr)
    df_jugadores = _cargar_df_jugadores_nba()
    memoria_equipos = cargar_memoria_equipos()

    lineas_raw: list[str] = []
    for raw_l in texto_ocr.splitlines():
        l_clean = raw_l.strip()
        if not l_clean:
            continue
        if "|" not in l_clean and lineas_raw and "|" in lineas_raw[-1]:
            lineas_raw[-1] = f"{lineas_raw[-1]} {l_clean}"
        else:
            lineas_raw.append(l_clean)

    diagnosticos: list[dict[str, str]] = []

    equipos_lesionados: dict[str, list[str]] = {}
    for alerta in alertas_lesiones:
        if not isinstance(alerta, dict):
            continue
        equipo = _norm(alerta.get("equipo", ""))
        if equipo:
            tag = f"{alerta.get('jugador', 'Jugador')} ({alerta.get('estatus', 'OUT')})"
            if tag not in equipos_lesionados.setdefault(equipo, []):
                equipos_lesionados[equipo].append(tag)

    lineas_estructuradas = [l for l in lineas_raw if "|" in l]
    if lineas_estructuradas:
        for linea_sel in lineas_estructuradas:
            partes_sel = [p.strip() for p in linea_sel.split("|") if p.strip()]
            ln = _norm(linea_sel)
            encontro_matchup = False

            for _, row in matchups.iterrows():
                local = str(row.get("Local", "")).strip()
                visitante = str(row.get("Visitante", "")).strip()
                loc_n, vis_n = _norm(local), _norm(visitante)
                if not (_equipo_en_texto(local, ln, linea_sel) or _equipo_en_texto(visitante, ln, linea_sel)):
                    continue

                encontro_matchup = True
                ganador = str(row.get("Pred_Ganador", "N/A"))
                prob = _numero(row.get("Prob_Ganador_Pct"), float("nan"))
                linea_total = _numero(row.get("Line_Apuesta"))
                sim_total = _numero(row.get("Promedio_Simulado"))
                proy_local = _numero(row.get("Proy_Local"))
                proy_visita = _numero(row.get("Proy_Visita"))

                bajas: list[str] = []
                for eq_n in (loc_n, vis_n):
                    if eq_n in equipos_lesionados:
                        for b in equipos_lesionados[eq_n]:
                            if b not in bajas:
                                bajas.append(b)

                accion, detalle = _analizar_bloque_apuesta(
                    [linea_sel],
                    local,
                    visitante,
                    ganador,
                    prob,
                    linea_total,
                    sim_total,
                    proy_local,
                    proy_visita,
                    bajas,
                    df_jugadores=df_jugadores,
                    memoria_equipos=memoria_equipos,
                )
                diagnosticos.append({
                    "partido": f"{local} vs {visitante}",
                    "accion": accion,
                    "detalle": detalle,
                })
                break

            if not encontro_matchup and len(partes_sel) >= 5 and "player prop" in _norm(partes_sel[1]):
                accion, detalle = _evaluar_player_prop_captura(
                    jugador_raw=partes_sel[2],
                    mercado_raw=partes_sel[3],
                    seleccion_raw=partes_sel[4],
                    df_jugadores=df_jugadores,
                    memoria_equipos=memoria_equipos,
                    bajas=[],
                )
                diagnosticos.append({
                    "partido": partes_sel[0],
                    "accion": accion,
                    "detalle": detalle,
                })

        if diagnosticos:
            return diagnosticos

    for _, row in matchups.iterrows():
        local = str(row.get("Local", "")).strip()
        visitante = str(row.get("Visitante", "")).strip()
        loc_n, vis_n = _norm(local), _norm(visitante)
        if not (_equipo_en_texto(local, texto_norm, texto_ocr) or _equipo_en_texto(visitante, texto_norm, texto_ocr)):
            continue

        ganador = str(row.get("Pred_Ganador", "N/A"))
        prob = _numero(row.get("Prob_Ganador_Pct"), float("nan"))
        linea_total = _numero(row.get("Line_Apuesta"))
        sim_total = _numero(row.get("Promedio_Simulado"))
        proy_local = _numero(row.get("Proy_Local"))
        proy_visita = _numero(row.get("Proy_Visita"))

        bajas = []
        for eq_n in (loc_n, vis_n):
            if eq_n in equipos_lesionados:
                for b in equipos_lesionados[eq_n]:
                    if b not in bajas:
                        bajas.append(b)

        sub_bloques: list[list[str]] = []
        en_partido = False
        for idx, l_txt in enumerate(lineas_raw):
            ln = _norm(l_txt)
            es_este_partido = _equipo_en_texto(local, ln, l_txt) or _equipo_en_texto(visitante, ln, l_txt)
            if es_este_partido:
                en_partido = True
                if re.search(r"([+-]?\d+(?:[.,]\d+)?)", l_txt) and not re.search(r"\d+\s*h\s*[:]\s*\d+", l_txt.lower()):
                    sub_bloques.append([l_txt])
            elif en_partido:
                otro_equipo = any(
                    _equipo_en_texto(eq_otro, ln, l_txt)
                    for eq_otro in _SINONIMOS_BOLETO.keys()
                    if eq_otro not in loc_n and eq_otro not in vis_n
                )
                if otro_equipo:
                    en_partido = False
                    continue
                if re.search(r"\b(menos|mas|over|under)\b|[+-]\d+(?:[.,]\d+)?", ln):
                    ctx = [lineas_raw[idx - 1], l_txt] if idx > 0 else [l_txt]
                    sub_bloques.append(ctx)

        if not sub_bloques:
            sub_bloques = [[l for l in lineas_raw if _equipo_en_texto(local, _norm(l), l) or _equipo_en_texto(visitante, _norm(l), l)]]

        vistos_detalle: set[str] = set()
        for bloque in sub_bloques:
            accion, detalle = _analizar_bloque_apuesta(
                bloque,
                local,
                visitante,
                ganador,
                prob,
                linea_total,
                sim_total,
                proy_local,
                proy_visita,
                bajas,
                df_jugadores=df_jugadores,
                memoria_equipos=memoria_equipos,
            )
            if detalle not in vistos_detalle:
                vistos_detalle.add(detalle)
                diagnosticos.append({
                    "partido": f"{local} vs {visitante}",
                    "accion": accion,
                    "detalle": detalle,
                })

    return diagnosticos
