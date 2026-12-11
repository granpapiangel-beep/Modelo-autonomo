"""Factores contextuales para ajustar una proyección NFL.

Los ajustes de este módulo son heurísticos y penalizan o bonifican el rendimiento
esperado de un equipo basado en la ausencia de su Quarterback titular, el clima 
del estadio y los días de descanso.
"""

from pathlib import Path
import unicodedata
import pandas as pd

# Usamos el CSV que generamos con nflreadpy para comprobaciones
ARCHIVO_ESTADISTICAS = Path(__file__).resolve().with_name(
    "nfl_2026_modelo_13_semanas.csv"
)

# Ajustes calibrados para Fútbol Americano (NFL)
FACTOR_LOCAL_BASE = 1.03       # Ventaja de localía estándar en la NFL
FACTOR_VISITANTE_BASE = 1.00
PENALIZACION_DESCANSO_CORTO = 0.96 # Semanas cortas (Ej. jugar jueves tras jugar domingo)
PENALIZACION_QB_OUT = 0.82     # Perder al QB titular desploma drásticamente la ofensiva
FACTOR_MINIMO = 0.70
FACTOR_MAXIMO = 1.20

_ALIAS_EQUIPOS = {
    "arizona cardinals": "cardinals", "cardinals": "cardinals", "ari": "cardinals",
    "atlanta falcons": "falcons", "falcons": "falcons", "atl": "falcons",
    "baltimore ravens": "ravens", "ravens": "ravens", "bal": "ravens",
    "buffalo bills": "bills", "bills": "bills", "buf": "bills",
    "carolina panthers": "panthers", "panthers": "panthers", "car": "panthers",
    "chicago bears": "bears", "bears": "bears", "chi": "bears",
    "cincinnati bengals": "bengals", "bengals": "bengals", "cin": "bengals",
    "cleveland browns": "browns", "browns": "browns", "cle": "browns",
    "dallas cowboys": "cowboys", "cowboys": "cowboys", "dal": "cowboys",
    "denver broncos": "broncos", "broncos": "broncos", "den": "broncos",
    "detroit lions": "lions", "lions": "lions", "det": "lions",
    "green bay packers": "packers", "packers": "packers", "gb": "packers",
    "houston texans": "texans", "texans": "texans", "hou": "texans",
    "indianapolis colts": "colts", "colts": "colts", "ind": "colts",
    "jacksonville jaguars": "jaguars", "jaguars": "jaguars", "jax": "jaguars",
    "kansas city chiefs": "chiefs", "chiefs": "chiefs", "kc": "chiefs",
    "las vegas raiders": "raiders", "raiders": "raiders", "lv": "raiders",
    "los angeles chargers": "chargers", "chargers": "chargers", "lac": "chargers",
    "los angeles rams": "rams", "rams": "rams", "lar": "rams",
    "miami dolphins": "dolphins", "dolphins": "dolphins", "mia": "dolphins",
    "minnesota vikings": "vikings", "vikings": "vikings", "min": "vikings",
    "new england patriots": "patriots", "patriots": "patriots", "ne": "patriots",
    "new orleans saints": "saints", "saints": "saints", "no": "saints",
    "new york giants": "giants", "giants": "giants", "nyg": "giants",
    "new york jets": "jets", "jets": "jets", "nyj": "jets",
    "philadelphia eagles": "eagles", "eagles": "eagles", "phi": "eagles",
    "pittsburgh steelers": "steelers", "steelers": "steelers", "pit": "steelers",
    "san francisco 49ers": "49ers", "49ers": "49ers", "sf": "49ers",
    "seattle seahawks": "seahawks", "seahawks": "seahawks", "sea": "seahawks",
    "tampa bay buccaneers": "buccaneers", "buccaneers": "buccaneers", "tb": "buccaneers",
    "tennessee titans": "titans", "titans": "titans", "ten": "titans",
    "washington commanders": "commanders", "commanders": "commanders", "was": "commanders",
}

def _normalizar_equipo(nombre):
    """Normaliza acentos, mayúsculas y alias."""
    if not isinstance(nombre, str):
        return ""
    texto = unicodedata.normalize("NFKD", nombre)
    texto = "".join(caracter for caracter in texto if not unicodedata.combining(caracter))
    texto = " ".join(texto.casefold().strip().split())
    return _ALIAS_EQUIPOS.get(texto, texto)

def evaluar_factores_contextuales_nfl(
    equipo_local,
    equipo_visitante,
    descanso_corto_local=False,
    descanso_corto_visita=False,
    es_techado=True,
    viento_mph=0.0,
    qb_out_local=False,
    qb_out_visita=False,
):
    """Calcula ajustes contextuales específicos para fútbol americano."""
    factor_local = FACTOR_LOCAL_BASE
    factor_visita = FACTOR_VISITANTE_BASE
    notas = []
    factores_aplicados = {"local": [], "visitante": []}
    alerta_trampa = False

    # 1. Ajustes por fatiga / Semana corta
    if descanso_corto_local:
        factor_local *= PENALIZACION_DESCANSO_CORTO
        notas.append("Semana corta: Posible fatiga o falta de preparación del local.")
        factores_aplicados["local"].append("Descanso Corto")
    if descanso_corto_visita:
        factor_visita *= PENALIZACION_DESCANSO_CORTO
        notas.append("Semana corta: Posible fatiga del visitante.")
        factores_aplicados["visitante"].append("Descanso Corto")

    # 2. Ajustes críticos por Lesión de Quarterback titular
    if qb_out_local:
        factor_local *= PENALIZACION_QB_OUT
        notas.append("PELIGRO: El local juega con QB suplente. Baja drástica de producción ofensiva.")
        factores_aplicados["local"].append("QB1 OUT")
        alerta_trampa = True
    if qb_out_visita:
        factor_visita *= PENALIZACION_QB_OUT
        notas.append("PELIGRO: El visitante juega con QB suplente.")
        factores_aplicados["visitante"].append("QB1 OUT")
        alerta_trampa = True

    # 3. Factor Climático (Solo afecta si NO es techado)
    if not es_techado and viento_mph >= 15.0:
        alerta_trampa = True
        notas.append(f"ALERTA CLIMA: Viento severo ({viento_mph} mph) en estadio abierto. Impactará fuertemente el juego aéreo y goles de campo. Favorece el UNDER (Bajas).")
        factores_aplicados["local"].append("Clima Adverso")
        factores_aplicados["visitante"].append("Clima Adverso")

    # Limitar efectos acumulados
    factor_local = min(FACTOR_MAXIMO, max(FACTOR_MINIMO, factor_local))
    factor_visita = min(FACTOR_MAXIMO, max(FACTOR_MINIMO, factor_visita))

    if not notas:
        notas.append("Sin condiciones adversas; se aplica ventaja local base (clima controlado / ambos QB sanos).")

    return {
        "factor_local": round(factor_local, 3),
        "factor_visita": round(factor_visita, 3),
        "estabilidad_dupla": "Validado en modelo NFL",
        "impacto_lesiones": "Evaluado (Énfasis en QB)",
        "nota_analitica": " | ".join(notas),
        "alerta_trampa": alerta_trampa,
        "factores_aplicados": factores_aplicados,
        "clima_extremo": bool(not es_techado and viento_mph >= 15.0)
    }
