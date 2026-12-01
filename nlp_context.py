from __future__ import annotations

import json
import logging
import os
import re
import time
import xml.etree.ElementTree as ET
from typing import Any

import requests


_RSS_URLS = [
    "https://www.espn.com/espn/rss/nba/news",
    "https://basketball.realgm.com/rss/wiretap/0/0.xml",
]
_ESPN_NEWS_API = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/news?limit=25"


def _descubrir_modelos_disponibles(api_key: str) -> list[str]:
    """Filtra únicamente los modelos 3.x / Gemma 3 vigentes en tu cuenta."""
    prioridad = [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-3.8-pro",
        "gemma-3-27b-it",
        "gemma-3-12b-it",
    ]
    disponibles: set[str] = set()
    try:
        resp = requests.get(
            f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}",
            timeout=10,
        )
        if resp.status_code == 200:
            for m in resp.json().get("models", []):
                if "generateContent" not in m.get("supportedGenerationMethods", []):
                    continue
                nombre = str(m.get("name", "")).replace("models/", "").strip()
                # Excluir explícitamente modelos 1.x, 2.x, image, tts, robotics o audio
                if any(bad in nombre for bad in ("1.0", "1.5", "2.0", "2.5", "image", "tts", "audio", "robotics", "embedding")):
                    continue
                if nombre:
                    disponibles.add(nombre)
    except Exception:
        pass

    if not disponibles:
        return ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemma-3-27b-it"]

    ordenados = [m for m in prioridad if m in disponibles]
    extras = [m for m in sorted(disponibles) if m not in ordenados]
    return (ordenados + extras)[:5]


def _llamar_gemini_con_respaldo(
    api_key: str,
    payload: dict[str, Any],
    timeout: int = 25,
) -> dict[str, Any] | None:
    """Llama a los modelos 3.x / Gemma 3 con backoff exponencial."""
    modelos = _descubrir_modelos_disponibles(api_key)
    esperas_segundos = (3, 6, 12)
    ultimo_status = None
    ultimo_detalle = ""

    for idx_m, modelo in enumerate(modelos):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{modelo}:generateContent?key={api_key}"
        max_intentos = len(esperas_segundos) + 1 if idx_m == 0 else 2

        payload_actual = json.loads(json.dumps(payload))
        if modelo.startswith("gemma"):
            payload_actual.get("generationConfig", {}).pop("responseMimeType", None)

        for intento in range(max_intentos):
            try:
                resp = requests.post(url, json=payload_actual, timeout=timeout)
                if resp.status_code == 200:
                    if idx_m > 0 or intento > 0:
                        logging.info(f"✅ Capa NLP completada usando {modelo} (intento {intento + 1}).")
                    return resp.json()

                ultimo_status = resp.status_code
                ultimo_detalle = resp.text[:200]

                if resp.status_code in (429, 500, 502, 503, 504):
                    if intento < max_intentos - 1:
                        espera = esperas_segundos[min(intento, len(esperas_segundos) - 1)]
                        logging.warning(f"⏳ {modelo} ocupado (HTTP {resp.status_code}). Reintentando en {espera}s...")
                        time.sleep(espera)
                        continue
                    logging.info(f"↪️ {modelo} saturado; probando siguiente modelo disponible...")
                    break
                elif resp.status_code in (400, 404):
                    break
                else:
                    logging.warning(f"Gemini API respondió HTTP {resp.status_code}: {ultimo_detalle}")
                    return None
            except requests.RequestException as e:
                ultimo_detalle = str(e)
                if intento < max_intentos - 1:
                    time.sleep(3)
                    continue
                break

    logging.warning(f"API de IA saturada tras probar {modelos} (último HTTP {ultimo_status}). Activando análisis NLP local.")
    return None


def _obtener_titulares_nba(max_items: int = 35) -> list[str]:
    """Recopila titulares y resúmenes recientes de ESPN JSON y feeds RSS gratuitos."""
    titulares: list[str] = []

    try:
        resp = requests.get(_ESPN_NEWS_API, timeout=8)
        if resp.status_code == 200:
            for art in resp.json().get("articles", [])[:20]:
                titulo = str(art.get("headline", "")).strip()
                desc = str(art.get("description", "")).strip()
                if titulo:
                    titulares.append(f"- {titulo}: {desc}" if desc else f"- {titulo}")
    except Exception as e:
        logging.warning(f"No se pudo leer ESPN News API: {e}")

    for url in _RSS_URLS:
        try:
            resp = requests.get(url, timeout=8)
            if resp.status_code != 200:
                continue
            root = ET.fromstring(resp.content)
            for item in root.findall(".//item")[:15]:
                title_el = item.find("title")
                desc_el = item.find("description")
                titulo = title_el.text.strip() if title_el is not None and title_el.text else ""
                desc = re.sub(r"<[^>]+>", "", desc_el.text or "").strip() if desc_el is not None else ""
                if titulo and not any(titulo[:35] in t for t in titulares):
                    titulares.append(f"- {titulo}: {desc[:180]}" if desc else f"- {titulo}")
        except Exception as e:
            logging.warning(f"No se pudo leer RSS ({url}): {e}")

    return titulares[:max_items]


def _analisis_nlp_local_respaldo(
    partidos: list[dict[str, Any]],
    alertas_lesiones: list[dict[str, Any]],
    titulares: list[str],
) -> dict[str, dict[str, Any]]:
    """Respaldo determinista usando titulares RSS + alertas médicas si Gemini está saturado."""
    salida: dict[str, dict[str, Any]] = {}
    palabras_baja = ("out", "ruled out", "will not play", "miss", "injury", "injured", "rest", "sidelined", "surgery")
    palabras_regreso = ("return", "available", "cleared", "will play", "upgrade", "probable")

    for p in partidos:
        loc = p["local"]
        vis = p["visitante"]
        llave = f"{loc} vs {vis}"

        bajas_loc = [a for a in alertas_lesiones if loc.lower() in str(a.get("equipo", "")).lower() and "OUT" in str(a.get("estatus", "")).upper()]
        bajas_vis = [a for a in alertas_lesiones if vis.lower() in str(a.get("equipo", "")).lower() and "OUT" in str(a.get("estatus", "")).upper()]

        adj_l = -min(3.0, len(bajas_loc) * 0.75)
        adj_v = -min(3.0, len(bajas_vis) * 0.75)
        notas: list[str] = []

        for t in titulares:
            tl = t.lower()
            if loc.lower() in tl:
                if any(w in tl for w in palabras_baja):
                    adj_l -= 1.0
                    notas.append(f"Alerta noticia en {loc}")
                elif any(w in tl for w in palabras_regreso):
                    adj_l += 1.0
                    notas.append(f"Posible regreso en {loc}")
            if vis.lower() in tl:
                if any(w in tl for w in palabras_baja):
                    adj_v -= 1.0
                    notas.append(f"Alerta noticia en {vis}")
                elif any(w in tl for w in palabras_regreso):
                    adj_v += 1.0
                    notas.append(f"Posible regreso en {vis}")

        adj_l = round(max(-6.0, min(4.0, adj_l)), 2)
        adj_v = round(max(-6.0, min(4.0, adj_v)), 2)

        if notas:
            resumen = f"Modo respaldo RSS: {', '.join(dict.fromkeys(notas))[:95]}."
        elif bajas_loc or bajas_vis:
            resumen = f"Bajas confirmadas: {len(bajas_loc)} en {loc}, {len(bajas_vis)} en {vis}."
        else:
            resumen = "Sin novedades críticas en titulares ni reporte médico."

        salida[llave] = {
            "ajuste_local": adj_l,
            "ajuste_visita": adj_v,
            "resumen_tactico": resumen,
        }

    logging.info(f"🛡️ Capa NLP de respaldo local aplicada a {len(salida)} partidos.")
    return salida


def analizar_contexto_nlp_jornada(
    partidos: list[dict[str, Any]],
    alertas_lesiones: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """
    Analiza titulares RSS + reportes médicos con IA (o respaldo local si hay HTTP 503)
    y devuelve ajustes acotados (-6.0 a +4.0 pts) y un resumen táctico por partido.
    """
    if not partidos:
        return {}

    titulares = _obtener_titulares_nba()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        logging.info("ℹ️ GEMINI_API_KEY no configurada; usando análisis NLP local.")
        return _analisis_nlp_local_respaldo(partidos, alertas_lesiones, titulares)

    lista_juegos = [f"{p['local']} vs {p['visitante']} ({p.get('fecha', '')})" for p in partidos]
    resumen_lesiones = [
        f"{a.get('equipo')}: {a.get('jugador')} ({a.get('estatus')} - {a.get('motivo')})"
        for a in alertas_lesiones
    ]

    prompt = f"""Eres un analista cuantitativo de la NBA. Analiza las noticias y reportes médicos para ajustar proyecciones de puntos.

PARTIDOS EN CARTELERA:
{chr(10).join(lista_juegos)}

LESIONES REPORTADAS:
{chr(10).join(resumen_lesiones) if resumen_lesiones else "Sin alertas críticas"}

NOTICIAS Y RUMORES RECIENTES (RSS / ESPN):
{chr(10).join(titulares) if titulares else "Sin noticias nuevas"}

INSTRUCCIONES ESTRICTAS:
1. Para cada partido en cartelera, evalúa si hay contexto relevante en las noticias o lesiones (restricción de minutos, descanso de titulares, regreso de estrella, viajes pesados o tanking).
2. Devuelve ÚNICAMENTE un objeto JSON válido donde cada llave sea exactamente "Local vs Visitante" tal como aparece en la lista.
3. Cada valor debe tener:
  - "ajuste_local": número entre -6.0 y 4.0 (0.0 si no hay impacto extra).
  - "ajuste_visita": número entre -6.0 y 4.0 (0.0 si no hay impacto extra).
  - "resumen_tactico": máximo 18 palabras en español resumiendo el factor clave del partido.
4. No incluyas markdown, bloques ```json ni texto fuera del JSON."""

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }

    try:
        data = _llamar_gemini_con_respaldo(api_key, payload, timeout=25)
        if not data:
            return _analisis_nlp_local_respaldo(partidos, alertas_lesiones, titulares)

        texto_json = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        texto_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", texto_json).strip()
        match_obj = re.search(r"\{.*\}", texto_json, re.DOTALL)
        if match_obj:
            texto_json = match_obj.group(0)
        resultado_raw = json.loads(texto_json)

        salida_limpia: dict[str, dict[str, Any]] = {}
        for clave, val in resultado_raw.items():
            if not isinstance(val, dict):
                continue
            adj_l = max(-6.0, min(4.0, float(val.get("ajuste_local", 0.0))))
            adj_v = max(-6.0, min(4.0, float(val.get("ajuste_visita", 0.0))))
            resumen = str(val.get("resumen_tactico", "")).strip()
            salida_limpia[clave] = {
                "ajuste_local": round(adj_l, 2),
                "ajuste_visita": round(adj_v, 2),
                "resumen_tactico": resumen,
            }

        logging.info(f"🧠 Capa NLP completada: {len(salida_limpia)} partidos enriquecidos con noticias en vivo.")
        return salida_limpia
    except Exception as e:
        logging.warning(f"Error procesando respuesta NLP de Gemini: {e}; usando respaldo local.")
        return _analisis_nlp_local_respaldo(partidos, alertas_lesiones, titulares)
