from datetime import datetime


def generar_reporte_individual(paciente, clase_predicha, probabilidad, resultado_reglas):
    """
    Genera un reporte textual individual del resultado del DSS.

    Parámetros:
    - paciente: diccionario con datos clínicos del paciente.
    - clase_predicha: clase generada por el modelo predictivo.
    - probabilidad: probabilidad estimada de riesgo cardiovascular.
    - resultado_reglas: salida del motor de reglas clínicas.

    Retorna:
    - reporte en formato texto.
    """

    fecha = datetime.now().strftime("%d/%m/%Y %H:%M:%S")

    nivel_riesgo = resultado_reglas["nivel_riesgo"]
    reglas_activadas = resultado_reglas["reglas_activadas"]
    factores_relevantes = resultado_reglas["factores_relevantes"]
    recomendaciones = resultado_reglas["recomendaciones"]

    reporte = f"""
CARDIODSS-AI
Sistema de Soporte a la Decisión basado en IA explicable
para la evaluación temprana del riesgo cardiovascular

REPORTE DSS INDIVIDUAL
Fecha de generación: {fecha}

------------------------------------------------------------
1. DATOS CLÍNICOS DEL PACIENTE
------------------------------------------------------------
Edad: {paciente.get("age")}
Sexo: {"Masculino" if paciente.get("sex") == 1 else "Femenino"}
Tipo de dolor torácico: {paciente.get("cp")}
Presión arterial en reposo: {paciente.get("trestbps")} mmHg
Colesterol sérico: {paciente.get("chol")} mg/dl
Glucosa en ayunas > 120 mg/dl: {"Sí" if paciente.get("fbs") == 1 else "No"}
Resultado electrocardiográfico: {paciente.get("restecg")}
Frecuencia cardíaca máxima alcanzada: {paciente.get("thalach")}
Angina inducida por ejercicio: {"Sí" if paciente.get("exang") == 1 else "No"}
Depresión ST inducida por ejercicio: {paciente.get("oldpeak")}
Pendiente del segmento ST: {paciente.get("slope")}
Número de vasos principales coloreados: {paciente.get("ca")}
Resultado thal: {paciente.get("thal")}

------------------------------------------------------------
2. RESULTADO DEL MODELO PREDICTIVO
------------------------------------------------------------
Clase predicha: {clase_predicha}
Interpretación de clase: {"Presencia probable de riesgo cardiovascular" if clase_predicha == 1 else "Ausencia probable de riesgo cardiovascular"}
Probabilidad estimada de riesgo: {probabilidad:.2%}

------------------------------------------------------------
3. RESULTADO DEL MOTOR DE REGLAS
------------------------------------------------------------
Nivel de riesgo DSS: {nivel_riesgo}

Reglas clínicas activadas:
{chr(10).join("- " + regla for regla in reglas_activadas)}

Factores clínicos relevantes:
{chr(10).join("- " + factor for factor in factores_relevantes)}

------------------------------------------------------------
4. RECOMENDACIONES DEL DSS
------------------------------------------------------------
{chr(10).join("- " + rec for rec in recomendaciones)}

------------------------------------------------------------
5. INTERPRETACIÓN GENERAL
------------------------------------------------------------
La decisión asistida se genera mediante la combinación de un modelo predictivo
entrenado con datos clínicos estructurados y un motor de reglas clínicas IF-THEN.

El resultado debe interpretarse como apoyo a la toma de decisiones y no como
diagnóstico médico definitivo. El profesional de salud conserva la responsabilidad
final de valorar el caso, integrar antecedentes clínicos y decidir la conducta
más adecuada.

------------------------------------------------------------
6. ADVERTENCIA ÉTICA Y METODOLÓGICA
------------------------------------------------------------
CardioDSS-AI es un prototipo académico y demostrativo. No debe utilizarse para
diagnóstico clínico real ni para tomar decisiones médicas sin supervisión
profesional. Las métricas y resultados del modelo deben entenderse dentro del
alcance limitado de la base de datos de prueba utilizada.
"""

    return reporte.strip()
