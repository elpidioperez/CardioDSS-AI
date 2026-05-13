def calcular_puntaje(indicador_1, indicador_2, indicador_3):
    """
    Calcula el puntaje promedio del DSS IA.
    """
    return (indicador_1 + indicador_2 + indicador_3) / 3


def clasificar_nivel(puntaje):
    """
    Clasifica el nivel de riesgo o prioridad según el puntaje.
    """
    if puntaje >= 70:
        return "Alto", "Se recomienda intervención prioritaria y seguimiento detallado.", "error"
    elif puntaje >= 40:
        return "Medio", "Se recomienda seguimiento moderado y acciones preventivas.", "warning"
    else:
        return "Bajo", "Se recomienda monitoreo general sin intervención urgente.", "success"
