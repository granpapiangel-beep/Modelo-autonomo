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

_GEMINI_MODELOS_RESPALDO = (
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
)


def _llamar_gemini_con_respaldo(
    api_key: str,
    payload: dict[str, Any],
    timeout: int = 25,
    max_reintentos: int = 3,
) -> dict[str, Any] | None:
    """Llama a Gemini con backoff exponencial y cambio automático de modelo ante HTTP 503/429."""
    ultimo_status = None
    ultimo_detalle = ""

    for modelo in _GEMINI_MODELOS_RESPALDO:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{modelo}:generateContent?key={api_key}"
        for intento in range(max_reintentos):
            try:
                resp = requests.post(url, json=payload, timeout=timeout)
                if resp.status_code == 200:
                    if modelo != _GEMINI_MODELOS_RESPALDO[0] or intento > 0:
                        logging.info(f"✅ Gemini NLP respondió con éxito usando {modelo} (intento {intento + 1}).")
                    return resp.json()

                ultimo_status = resp.status_code
                ultimo_detalle = resp.text[:200]

                if resp.status_code in (429, 500, 502, 503, 504):
                    if intento < max_reintentos - 1:
                        espera = 2 ** (intento + 1)
                        logging.info(f"⏳ Gemini ({modelo}) HTTP {resp.status_code}; reintentando en {espera}s...")
                        time.sleep(espera)
                        continue
                    logging.info(f"↪️ {modelo} saturado; probando siguiente modelo de respaldo...")
                    break
                else:
                    # Errores 400/401/404: pasar directo al siguiente modelo si es 404, o abortar si es auth
                    if resp.status_code == 404:
                        break
                    logging.warning(f"Gemini API respondió HTTP {resp.status_code}: {ultimo_detalle}")
                    return None
            except requests.RequestException as e:
                ultimo_detalle = str(e)
                if intento < max_reintentos - 1:
                    time.sleep(2 ** (intento + 1))
                    continue
                break

    logging.warning(f"Gemini API no disponible tras agotar respaldos (último HTTP {ultimo_status}): {ultimo_detalle}")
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


def analizar_contexto_nlp_jornada(
    partidos: list[dict[str, Any]],
    alertas_lesiones: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """
    Analiza titulares RSS + reportes médicos con Gemini (nivel gratuito) y devuelve
    ajustes acotados (-6.0 a +4.0 pts) y un resumen táctico de 1 línea por partido.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or not partidos:
        if not api_key:
            logging.info("ℹ️ GEMINI_API_KEY no configurada; omitiendo capa NLP externa.")
        return {}

    titulares = _obtener_titulares_nba()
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
        data = _llamar_gemini_con_respaldo(api_key, payload, timeout=25, max_reintentos=3)
        if not data:
            return {}

        texto_json = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        texto_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", texto_json).strip()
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
        logging.warning(f"Error procesando respuesta NLP de Gemini: {e}")
        return {}
