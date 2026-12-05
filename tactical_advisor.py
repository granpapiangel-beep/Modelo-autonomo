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


_HISTORIAL_FILE = Path(__file__).resolve().with_name("historial_evaluaciones_nba.csv")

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
            r"\b(BALANCE|DISPONIBLE|MONTO|MOMIO|GANANCIA|RECOMPENSA|ASCENSO|SELECCIONES|VER|TODOS|ACEPTAR|SIEMPRE|CAMBIO|TICKET|DESLIZA|JUGAR|SPREAD|PUNTOS|TOTALES|MAS|MENOS|OVER|UNDER|HOY|SGP)\b",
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

    candidatos: list[dict[str, Any]] = []
    for _, row in matchups.iterrows():
        local = str(row.get("Local", "")).strip()
        visitante = str(row.get("Visitante", "")).strip()
        partido = f"{local} vs {visitante}"
        semaforo = str(row.get("Semaforo_Ganador", "")).upper()

        if "ROJO" not in semaforo:
            pick = str(row.get("Parley_Pick", "")).strip()
            prob = _numero(row.get("Parley_Prob"), 0.0)
            ev = _numero(row.get("Parley_EV"), 0.0)
            tipo = str(row.get("Parley_Tipo", "")).strip()
            detalle = str(row.get("Parley_Detalle", "")).strip()

            if pick and prob >= 58.0 and ev >= 1.5:
                tipo_low = tipo.lower()
                if "moneyline" in tipo_low or "(ml)" in pick.lower():
                    mercado = "ML"
                elif "total" in tipo_low or "altas" in pick.lower() or "bajas" in pick.lower():
                    mercado = "TOTAL"
                else:
                    mercado = "SPREAD"

                candidatos.append({
                    "partido": partido,
                    "seleccion": f"{pick} ({tipo})" if tipo else pick,
                    "confianza": round(prob, 1),
                    "tipo": tipo or "Pick EV+",
                    "mercado": mercado,
                    "razon": detalle,
                    "score": prob + (ev * 0.8) + (10.0 if mercado in ("ML", "SPREAD") else 4.0),
                })

        rec = str(row.get("Recomendacion_Autonoma", "")).strip()
        m_tot = re.search(
            r"Alternativa Totales[^:]*:\s*<b>([^<]+)</b>\s*\[([^\]]+)\]",
            rec,
            flags=re.IGNORECASE,
        )
        if m_tot and not any(c["partido"] == partido and c["mercado"] == "TOTAL" for c in candidatos):
            texto_tot = m_tot.group(1).strip()
            det_tot = m_tot.group(2).strip()
            m_prob = re.search(r"Prob\.\s*([0-9]+(?:\.[0-9]+)?)%", det_tot)
            prob_tot = float(m_prob.group(1)) if m_prob else 63.0
            if prob_tot >= 60.0:
                candidatos.append({
                    "partido": partido,
                    "seleccion": f"{texto_tot} (Totales)",
                    "confianza": round(prob_tot, 1),
                    "tipo": "Totales",
                    "mercado": "TOTAL",
                    "razon": det_tot,
                    "score": prob_tot + 6.0,
                })

    candidatos.sort(key=lambda item: item["score"], reverse=True)
    parley: list[dict[str, Any]] = []
    mercados_por_partido: dict[str, set[str]] = {}

    for item in candidatos:
        p = item["partido"]
        m = item["mercado"]
        usados = mercados_por_partido.setdefault(p, set())
        if m in usados or len(usados) >= 2:
            continue
        parley.append(item)
        usados.add(m)
        if len(parley) >= max_picks:
            break
    return parley


@st.cache_resource(show_spinner=False)
def _cargar_lector_ocr():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def _extraer_con_gemini_vision(img: Image.Image, api_key: str) -> str:
    """Lee la captura del boleto usando Gemini Vision con reintentos y modelos de respaldo."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    prompt = (
        "Extrae TODAS Y CADA UNA de las selecciones de apuestas de esta captura de parley NBA "
        "(si un mismo partido tiene 2 selecciones como Total y Spread o Total y Moneyline, escribe 2 líneas separadas). "
        "Por cada selección escribe una sola línea sin saltos de línea internos con este formato exacto:\n"
        "EQUIPO_O_PARTIDO | TIPO (SPREAD / TEAM_TOTAL / TOTAL_PARTIDO / MONEYLINE) | SELECCION_Y_LINEA\n"
        "Ejemplo:\n"
        "BOS vs DET | TOTAL_PARTIDO | Menos 209.5\n"
        "BOS vs DET | SPREAD | Boston Celtics +1.5\n"
        "MEM vs POR | TOTAL_PARTIDO | Menos 236.5\n"
        "MEM vs POR | SPREAD | Portland Trail Blazers +1.5\n"
        "No agregues encabezados, explicaciones ni texto extra."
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
) -> tuple[str, str]:
    texto_bloque = " | ".join(bloque_lineas)
    bn = _norm(texto_bloque)

    partes = [p.strip() for p in texto_bloque.split("|") if p.strip()]
    parte_tipo = _norm(partes[1]) if len(partes) >= 3 else bn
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

    # 1. PUNTOS TOTALES DE UN SOLO EQUIPO (Team Total: 75 a 155)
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

    # 2. TOTAL DE PUNTOS DEL PARTIDO (170 a 275)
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

    # 3. HÁNDICAP / SPREAD (-35 a +35)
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

    # 4. MONEYLINE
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
    """Audita CADA selección del boleto por separado (incluyendo múltiples picks SGP en el mismo partido)."""
    del historico
    texto_norm = _norm(texto_ocr)

    # Reconstruir líneas estructuradas con "|" si Gemini Vision insertó saltos de línea en medio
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

    # Si Gemini Vision devolvió líneas estructuradas con "|", evaluar línea por línea
    lineas_estructuradas = [l for l in lineas_raw if "|" in l]
    if lineas_estructuradas:
        for linea_sel in lineas_estructuradas:
            ln = _norm(linea_sel)
            for _, row in matchups.iterrows():
                local = str(row.get("Local", "")).strip()
                visitante = str(row.get("Visitante", "")).strip()
                loc_n, vis_n = _norm(local), _norm(visitante)
                if not (_equipo_en_texto(local, ln, linea_sel) or _equipo_en_texto(visitante, ln, linea_sel)):
                    continue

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
                )
                diagnosticos.append({
                    "partido": f"{local} vs {visitante}",
                    "accion": accion,
                    "detalle": detalle,
                })
                break

        if diagnosticos:
            return diagnosticos

    # Respaldo OCR local: segmentar por cada selección detectada en el boleto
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
            )
            if detalle not in vistos_detalle:
                vistos_detalle.add(detalle)
                diagnosticos.append({
                    "partido": f"{local} vs {visitante}",
                    "accion": accion,
                    "detalle": detalle,
                })

    return diagnosticos
