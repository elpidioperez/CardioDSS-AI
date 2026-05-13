def clasificar_riesgo_por_probabilidad(probabilidad):
    """
    Clasifica el nivel de riesgo cardiovascular según la probabilidad estimada.
    """
    if probabilidad >= 0.70:
        return "Alto"
    elif probabilidad >= 0.40:
        return "Moderado"
    else:
        return "Bajo"


def generar_recomendacion_base(nivel_riesgo):
    """
    Genera una recomendación inicial según el nivel de riesgo.
    """
    if nivel_riesgo == "Alto":
        return "Evaluación clínica prioritaria y posible derivación cardiológica."
    elif nivel_riesgo == "Moderado":
        return "Seguimiento médico, control de factores de riesgo y reevaluación preventiva."
    else:
        return "Educación preventiva, promoción de hábitos saludables y seguimiento rutinario."


def motor_reglas_cardio(paciente, probabilidad):
    """
    Motor de reglas clínicas para CardioDSS-AI.

    Recibe:
    - paciente: diccionario con variables clínicas.
    - probabilidad: probabilidad estimada por el modelo predictivo.

    Devuelve:
    - nivel de riesgo
    - reglas activadas
    - recomendaciones
    - factores clínicos relevantes
    """

    reglas_activadas = []
    recomendaciones = []
    factores_relevantes = []

    nivel_riesgo = clasificar_riesgo_por_probabilidad(probabilidad)
    recomendacion_base = generar_recomendacion_base(nivel_riesgo)

    recomendaciones.append(recomendacion_base)

    if probabilidad >= 0.70:
        reglas_activadas.append("R1: Probabilidad predictiva >= 0.70")
        factores_relevantes.append("Probabilidad elevada de riesgo cardiovascular")

    elif probabilidad >= 0.40:
        reglas_activadas.append("R2: Probabilidad predictiva entre 0.40 y 0.69")
        factores_relevantes.append("Probabilidad moderada de riesgo cardiovascular")

    else:
        reglas_activadas.append("R3: Probabilidad predictiva < 0.40")
        factores_relevantes.append("Probabilidad baja según el modelo predictivo")

    if paciente.get("trestbps", 0) >= 140:
        reglas_activadas.append("R4: Presión arterial sistólica elevada >= 140 mmHg")
        factores_relevantes.append("Presión arterial elevada")
        recomendaciones.append("Control de presión arterial y evaluación de hipertensión.")

    if paciente.get("chol", 0) >= 240:
        reglas_activadas.append("R5: Colesterol sérico elevado >= 240 mg/dl")
        factores_relevantes.append("Colesterol elevado")
        recomendaciones.append("Evaluar perfil lipídico y reforzar medidas nutricionales.")

    if paciente.get("exang", 0) == 1:
        reglas_activadas.append("R6: Angina inducida por ejercicio")
        factores_relevantes.append("Angina inducida por ejercicio")
        recomendaciones.append("Considerar evaluación cardiológica por síntoma asociado al esfuerzo.")

    if paciente.get("age", 0) >= 55 and paciente.get("chol", 0) >= 240:
        reglas_activadas.append("R7: Edad >= 55 combinada con colesterol elevado")
        factores_relevantes.append("Edad elevada con colesterol alto")
        recomendaciones.append("Priorizar intervención preventiva intensiva.")

    if nivel_riesgo == "Alto" and len(reglas_activadas) >= 3:
        reglas_activadas.append("R8: Riesgo alto con múltiples evidencias clínicas")
        factores_relevantes.append("Caso prioritario por múltiples factores")
        recomendaciones.append("Generar reporte destacado para revisión clínica.")

    resultado = {
        "nivel_riesgo": nivel_riesgo,
        "probabilidad": round(float(probabilidad), 4),
        "reglas_activadas": reglas_activadas,
        "factores_relevantes": factores_relevantes,
        "recomendaciones": sorted(set(recomendaciones))
    }

    return resultado
