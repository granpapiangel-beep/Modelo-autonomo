from __future__ import annotations


def evaluar_factores_contextuales_nfl(
    local_team: str,
    visitante_team: str,
    es_techado: bool = False,
    viento_mph: float = 0.0,
    qb_out_local: bool = False,
    qb_out_visita: bool = False,
) -> dict:
    """
    Calcula multiplicadores ofensivos y notas tácticas según clima, techo y bajas de QB1.
    """
    factor_local = 1.0
    factor_visita = 1.0
    notas: list[str] = []
    clima_extremo = False

    # 1. Impacto de clima y estadio
    if not es_techado:
        if viento_mph >= 20.0:
            factor_local *= 0.85
            factor_visita *= 0.85
            clima_extremo = True
            notas.append(f"ALERTA CLIMA: Viento severo ({viento_mph:.0f} mph) al aire libre; fuerte impacto en juego aéreo.")
        elif viento_mph >= 15.0:
            factor_local *= 0.92
            factor_visita *= 0.92
            clima_extremo = True
            notas.append(f"Viento moderado-alto ({viento_mph:.0f} mph); ventaja para el ataque terrestre.")

    # 2. Impacto de baja de QB titular
    if qb_out_local:
        factor_local *= 0.82
        notas.append(f"PELIGRO: {local_team} juega con QB suplente. Baja drástica de producción ofensiva.")

    if qb_out_visita:
        factor_visita *= 0.82
        notas.append(f"PELIGRO: {visitante_team} juega con QB suplente. Baja drástica de producción ofensiva.")

    nota_analitica = (
        " | ".join(notas)
        if notas
        else "Sin condiciones adversas; se aplica ventaja local base (clima controlado / ambos QB sanos)."
    )

    return {
        "factor_local": round(factor_local, 3),
        "factor_visita": round(factor_visita, 3),
        "nota_analitica": nota_analitica,
        "clima_extremo": clima_extremo,
    }
