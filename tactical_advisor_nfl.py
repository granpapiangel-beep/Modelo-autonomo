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

from memoria_equipos_nfl import (
    cargar_memoria_equipos_nfl,
    obtener_perfil_jugador_memoria_nfl,
)

_JUGADORES_NFL_FILE = Path(__file__).resolve().with_name("jugadores_nfl_stats.csv")

_GEMINI_VISION_MODELOS = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
)

_SINONIMOS_NFL: dict[str, tuple[str, ...]] = {
    "cardinals": ("cardinals", "arizona", "ari"),
    "falcons": ("falcons", "atlanta", "atl"),
    "ravens": ("ravens", "baltimore", "bal"),
    "bills": ("bills", "buffalo", "buf"),
    "panthers": ("panthers", "carolina", "car"),
    "bears": ("bears", "chicago", "chi"),
    "bengals": ("bengals", "cincinnati", "cin"),
    "browns": ("browns", "cleveland", "cle"),
    "cowboys": ("cowboys", "dallas", "dal"),
    "broncos": ("broncos", "denver", "den"),
    "lions": ("lions", "detroit", "det"),
    "packers": ("packers", "green bay", "gb"),
    "texans": ("texans", "houston", "hou"),
    "colts": ("colts", "indianapolis", "ind"),
    "jaguars": ("jaguars", "jacksonville", "jax"),
    "chiefs": ("chiefs", "kansas city", "kc"),
    "raiders": ("raiders", "las vegas", "lv"),
    "chargers": ("chargers", "los angeles chargers", "la chargers", "lac"),
    "rams": ("rams", "los angeles rams", "la rams", "lar"),
    "dolphins": ("dolphins", "miami", "mia"),
    "vikings": ("vikings", "minnesota", "min"),
    "patriots": ("patriots", "new england", "ne"),
    "saints": ("saints", "new orleans", "no"),
    "giants": ("giants", "new york giants", "ny giants", "nyg"),
    "jets": ("jets", "new york jets", "ny jets", "nyj"),
    "eagles": ("eagles", "philadelphia", "phi"),
    "steelers": ("steelers", "pittsburgh", "pit"),
    "49ers": ("49ers", "san francisco", "niners", "sf"),
    "seahawks": ("seahawks", "seattle", "sea"),
    "buccaneers": ("buccaneers", "tampa bay", "bucs", "tb"),
    "titans": ("titans", "tennessee", "ten"),
    "commanders": ("commanders", "washington", "was"),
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


def _variantes_equipo_nfl(equipo: str) -> tuple[str, ...]:
    eq_norm = _norm(equipo)
    if not eq_norm:
        return ()
    for clave, variantes in _SINONIMOS_NFL.items():
        if clave in eq_norm or eq_norm in clave:
            return variantes
    return (eq_norm,)


def _equipo_en_texto_nfl(equipo: str, texto_norm: str, texto_raw: str = "") -> bool:
    if not texto_norm:
        return False
    for variante in _variantes_equipo_nfl(equipo):
        if len(variante) >= 4 and variante in texto_norm:
            return True
    if texto_raw:
        raw_limpio = re.sub(
            r"\b(BALANCE|DISPONIBLE|MONTO|MOMIO|GANANCIA|SELECCIONES|VER|TODOS|TICKET|SPREAD|PUNTOS|TOTALES|MAS|MENOS|OVER|UNDER|HOY|SGP|YDS|PASE|TIERRA|REC|FG|PLAYER|PROP|NFL)\b",
            "",
            texto_raw,
        )
        for variante in _variantes_equipo_nfl(equipo):
            if len(variante) in (2, 3):
                sigla = variante.upper()
                if re.search(rf"(?<![A-Z]){sigla}(?![A-Z])", raw_limpio):
                    return True
    return False


@st.cache_resource(show_spinner=False)
def _cargar_lector_ocr():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def _extraer_con_gemini_vision_nfl(img: Image.Image, api_key: str) -> str:
    """Lee la captura del boleto NFL (incluyendo Player Props con flechas ↑/↓) usando Gemini Vision."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    prompt = (
        "Extrae TODAS Y CADA UNA de las selecciones de apuestas de esta captura de parley NFL "
        "(incluyendo Player Props de jugadores, Totales, Spreads y Moneylines). "
        "Si ves una flecha hacia arriba (↑) es 'Más'; si ves una flecha hacia abajo (↓) es 'Menos'.\n"
        "Usa EXACTAMENTE uno de estos dos formatos por línea (sin encabezados ni texto extra):\n"
        "1) Si es apuesta de JUGADOR (Player Prop):\n"
        "PARTIDO | PLAYER_PROP | NOMBRE_JUGADOR | MERCADO (YDS_PASE/YDS_TIERRA/YDS_REC/RECEPCIONES/ACARREOS/FG) | Más/Menos LINEA\n"
        "Ejemplo:\n"
        "KC vs BUF | PLAYER_PROP | Patrick Mahomes | YDS_PASE | Más 255.5\n"
        "KC vs BUF | PLAYER_PROP | James Cook | YDS_TIERRA | Menos 74.5\n"
        "2) Si es apuesta de EQUIPO o PARTIDO:\n"
        "PARTIDO | TIPO (SPREAD / TEAM_TOTAL / TOTAL_PARTIDO / MONEYLINE) | SELECCION_Y_LINEA\n"
        "Ejemplo:\n"
        "KC vs BUF | TOTAL_PARTIDO | Menos 47.5\n"
        "KC vs BUF | SPREAD | Buffalo Bills -2.5"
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


def extraer_texto_captura_nfl(imagen_file) -> str:
    img = Image.open(imagen_file).convert("RGB")
    if max(img.size) > 1100:
        img.thumbnail((1100, 1100), Image.Resampling.LANCZOS)

    api_key = _obtener_api_key()
    if api_key:
        try:
            texto_vision = _extraer_con_gemini_vision_nfl(img, api_key)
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


def _cargar_df_jugadores_nfl() -> pd.DataFrame:
    rutas_posibles = [
        _JUGADORES_NFL_FILE,
        Path("jugadores_nfl_stats.csv"),
        Path(__file__).resolve().parent.parent / "jugadores_nfl_stats.csv",
    ]
    for ruta in rutas_posibles:
        if ruta.is_file():
            try:
                df = pd.read_csv(ruta, encoding="utf-8-sig")
                if df.empty:
                    continue
                df.columns = [str(c).strip() for c in df.columns]
                for col in ("Yardas", "TD", "Acarreos", "Recepciones", "Targets", "FG_Anotados"):
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                return df
            except Exception:
                continue
    return pd.DataFrame()


def _evaluar_player_prop_nfl(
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
    if "PASE" in merc_u or "PASS" in merc_u:
        categoria, col_stat, unidad = "passing", "Yardas", "yds pase"
    elif "TIERRA" in merc_u or "RUSH" in merc_u:
        categoria, col_stat, unidad = "rushing", "Yardas", "yds tierra"
    elif "ACARREO" in merc_u or "ATTEMPT" in merc_u:
        categoria, col_stat, unidad = "rushing", "Acarreos", "acarreos"
    elif "RECEPCION" in merc_u and "YD" not in merc_u:
        categoria, col_stat, unidad = "receiving", "Recepciones", "recepciones"
    elif "FG" in merc_u or "GOL" in merc_u or "KICK" in merc_u:
        categoria, col_stat, unidad = "kicking", "FG_Anotados", "FG"
    else:
        categoria, col_stat, unidad = "receiving", "Yardas", "yds rec"

    if not np.isfinite(linea):
        return "AJUSTAR LÍNEA", f"Prop {jugador_raw} ({unidad}) · No se detectó la línea numérica."

    jug_n = _norm(jugador_raw)
    for b in bajas:
        if jug_n and jug_n in _norm(b) and any(k in b.upper() for k in ("OUT", "IR", "DOUBTFUL")):
            return "QUITAR", f"{jugador_raw} {direccion} {linea} {unidad} · ⚠️ Reportado OUT/IR en lesiones."

    if df_jugadores.empty or col_stat not in df_jugadores.columns or "Categoria" not in df_jugadores.columns:
        return "AJUSTAR LÍNEA", f"{jugador_raw} {direccion} {linea} {unidad} · Sin base de jugadores NFL disponible."

    df_j = df_jugadores[
        (df_jugadores["Categoria"].astype(str).str.lower() == categoria)
        & (df_jugadores["Jugador"].apply(lambda x: jug_n in _norm(str(x)) or _norm(str(x)) in jug_n))
    ].copy()
    df_j = df_j[df_j[col_stat].notna()].head(6)

    if len(df_j) < 3:
        return "AJUSTAR LÍNEA", f"{jugador_raw} {direccion} {linea} {unidad} · Pocos juegos recientes ({len(df_j)}) para validar patrón."

    vals = df_j[col_stat].astype(float).tolist()
    prom = float(np.mean(vals))
    mediana = float(np.median(vals))
    hits = sum(1 for v in vals if (v < linea if es_menos else v > linea))
    hit_rate = hits / len(vals)
    margen = (linea - prom) if es_menos else (prom - linea)

    equipo_jug = str(df_j.iloc[0].get("Equipo", ""))
    nota_mem = ""
    perfil = obtener_perfil_jugador_memoria_nfl(memoria_equipos, equipo_jug, jugador_raw)
    if perfil and perfil.get("tasa_acierto_prop") is not None and perfil.get("muestra_props", 0) >= 3:
        nota_mem = f" · 🧠 Hist {perfil['tasa_acierto_prop']*100:.0f}% ({perfil['muestra_props']})"

    resumen = (
        f"Prop {jugador_raw} {direccion} {linea:.1f} {unidad} · "
        f"Patrón {hits}/{len(vals)} ({hit_rate*100:.0f}%) · Prom {prom:.1f} / Med {mediana:.1f}{nota_mem}"
    )

    margen_min = 0.4 if col_stat in ("FG_Anotados", "Recepciones", "Acarreos") else 5.0
    if hit_rate >= 0.75 and margen >= margen_min:
        return "CONSERVAR", resumen
    if hit_rate >= 0.55 and margen >= -margen_min:
        return "AJUSTAR LÍNEA", f"{resumen} · Línea muy justa ({margen:+.1f} vs promedio)"
    return "QUITAR", f"{resumen} · En contra de la tendencia reciente ({margen:+.1f} vs línea)"


def _analizar_bloque_nfl(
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
    df_jugadores: pd.DataFrame,
    memoria_equipos: dict[str, Any] | None,
) -> tuple[str, str]:
    texto_bloque = " | ".join(bloque_lineas)
    bn = _norm(texto_bloque)

    partes = [p.strip() for p in texto_bloque.split("|") if p.strip()]
    parte_tipo = _norm(partes[1]) if len(partes) >= 3 else bn

    if "player prop" in parte_tipo and len(partes) >= 5:
        return _evaluar_player_prop_nfl(
            jugador_raw=partes[2],
            mercado_raw=partes[3],
            seleccion_raw=partes[4],
            df_jugadores=df_jugadores,
            memoria_equipos=memoria_equipos,
            bajas=bajas,
        )

    parte_eval = partes[-1] if partes else texto_bloque
    pn = _norm(parte_eval)

    tiene_loc = _equipo_en_texto_nfl(local, pn, parte_eval)
    tiene_vis = _equipo_en_texto_nfl(visitante, pn, parte_eval)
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
        m_num = re.search(r"([+-]?\d+(?:[.,]\d+)?)", l_txt)
        if m_num:
            cand = _numero(m_num.group(1))
            if np.isfinite(cand) and cand != 0:
                valor_linea = cand
                break

    alerta_baja = f" · ⚠️ Bajas: {', '.join(bajas[:4])}" if bajas else ""

    # Total de partido NFL (30 a 68 pts)
    if np.isfinite(valor_linea) and 30.0 <= abs(valor_linea) <= 68.0 and ("total partido" in parte_tipo or es_mas or es_menos):
        linea_p = abs(valor_linea)
        direccion = "Menos" if es_menos else "Más"
        proy_p = sim_total if np.isfinite(sim_total) else linea_total
        margen = (proy_p - linea_p) if direccion == "Más" else (linea_p - proy_p)
        if margen >= 3.0:
            return "CONSERVAR", f"Total {direccion} {linea_p:.1f} · Proyección: {proy_p:.1f} pts (+{margen:.1f} ventaja){alerta_baja}"
        if margen >= -1.5:
            return "AJUSTAR LÍNEA", f"Total {direccion} {linea_p:.1f} cerrado (Proy: {proy_p:.1f} pts){alerta_baja}"
        return "QUITAR", f"Total {direccion} {linea_p:.1f} contra proyección ({proy_p:.1f} pts){alerta_baja}"

    # Spread NFL
    if np.isfinite(valor_linea) and 0.5 <= abs(valor_linea) <= 25.0 and es_spread:
        eq_eval = equipo_objetivo or ganador
        proy_eq = proy_local if eq_eval == local else proy_visita
        proy_riv = proy_visita if eq_eval == local else proy_local
        margen_eq = (proy_eq - proy_riv) if (np.isfinite(proy_eq) and np.isfinite(proy_riv)) else 0.0
        colchon = margen_eq + valor_linea
        if colchon >= 3.0:
            return "CONSERVAR", f"Hándicap {eq_eval} ({valor_linea:+.1f}) · Margen proy {margen_eq:+.1f} (+{colchon:.1f} colchón){alerta_baja}"
        if colchon >= -1.0:
            return "AJUSTAR LÍNEA", f"Hándicap {eq_eval} ({valor_linea:+.1f}) muy justo (Margen proy {margen_eq:+.1f}){alerta_baja}"
        return "QUITAR", f"Hándicap {eq_eval} ({valor_linea:+.1f}) sin margen (Modelo ve {margen_eq:+.1f}){alerta_baja}"

    # Moneyline NFL
    eq_eval = equipo_objetivo or ganador
    es_fav = eq_eval == ganador
    if es_fav and np.isfinite(prob) and prob >= 64.0:
        return "CONSERVAR", f"{eq_eval} ML · Favorito sólido del modelo ({prob:.1f}%){alerta_baja}"
    if es_fav and np.isfinite(prob) and prob >= 56.0:
        return "AJUSTAR LÍNEA", f"{eq_eval} ML cerrado ({prob:.1f}%) · Mejor hándicap positivo (+3.5){alerta_baja}"
    return "QUITAR", f"{eq_eval} ML · Modelo favorece a {ganador} ({prob:.1f}%){alerta_baja}"


def auditar_parley_nfl_desde_texto(
    texto_ocr: str,
    matchups: pd.DataFrame,
    alertas_lesiones: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Audita cada selección de una captura de boleto NFL (Player Props, Spread, Totales, ML)."""
    df_jugadores = _cargar_df_jugadores_nfl()
    memoria_equipos = cargar_memoria_equipos_nfl()

    lineas_raw: list[str] = []
    for raw_l in texto_ocr.splitlines():
        l_clean = raw_l.strip()
        if not l_clean:
            continue
        if "|" not in l_clean and lineas_raw and "|" in lineas_raw[-1]:
            lineas_raw[-1] = f"{lineas_raw[-1]} {l_clean}"
        else:
            lineas_raw.append(l_clean)

    equipos_lesionados: dict[str, list[str]] = {}
    for alerta in alertas_lesiones:
        if not isinstance(alerta, dict):
            continue
        equipo = _norm(alerta.get("equipo", ""))
        if equipo:
            tag = f"{alerta.get('jugador', 'Jugador')} ({alerta.get('estatus', 'OUT')})"
            if tag not in equipos_lesionados.setdefault(equipo, []):
                equipos_lesionados[equipo].append(tag)

    diagnosticos: list[dict[str, str]] = []
    lineas_estructuradas = [l for l in lineas_raw if "|" in l]

    for linea_sel in lineas_estructuradas:
        partes_sel = [p.strip() for p in linea_sel.split("|") if p.strip()]
        ln = _norm(linea_sel)
        encontro = False

        for _, row in matchups.iterrows():
            local = str(row.get("home_team", "")).strip()
            visitante = str(row.get("away_team", "")).strip()
            loc_n, vis_n = _norm(local), _norm(visitante)
            if not (_equipo_en_texto_nfl(local, ln, linea_sel) or _equipo_en_texto_nfl(visitante, ln, linea_sel)):
                continue

            encontro = True
            ganador = str(row.get("Pred_Ganador", "N/A"))
            prob = _numero(row.get("Prob_Ganador_Pct"), float("nan"))
            linea_total = _numero(row.get("total_line"))
            sim_total = _numero(row.get("Promedio_Simulado"))
            proy_local = _numero(row.get("Proy_Local"))
            proy_visita = _numero(row.get("Proy_Visita"))

            bajas: list[str] = []
            for eq_n in (loc_n, vis_n):
                for b in equipos_lesionados.get(eq_n, []):
                    if b not in bajas:
                        bajas.append(b)

            accion, detalle = _analizar_bloque_nfl(
                [linea_sel], local, visitante, ganador, prob,
                linea_total, sim_total, proy_local, proy_visita,
                bajas, df_jugadores, memoria_equipos,
            )
            diagnosticos.append({
                "partido": f"{local} vs {visitante}",
                "accion": accion,
                "detalle": detalle,
            })
            break

        if not encontro and len(partes_sel) >= 5 and "player prop" in _norm(partes_sel[1]):
            accion, detalle = _evaluar_player_prop_nfl(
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

    return diagnosticos
