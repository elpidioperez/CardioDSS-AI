# CardioDSS-AI

## Sistema de Soporte a la Decisión basado en IA explicable para la evaluación temprana del riesgo cardiovascular

**CardioDSS-AI** es un prototipo funcional de Sistema de Soporte a la Decisión desarrollado en Python y Streamlit. Su objetivo es apoyar la evaluación temprana del riesgo cardiovascular mediante la integración de datos clínicos estructurados, un modelo predictivo de inteligencia artificial, reglas clínicas interpretables y una ontología ligera del dominio cardiovascular.

Este proyecto fue desarrollado como entrega final de la asignatura **Sistemas de Apoyo a la Decisión y Semántica Web**, en el marco del **Doctorado en Inteligencia Artificial y Aprendizaje Automático**.

---

## Sustentantes

- Elpidio Antonio Pérez Vargas
- Antonia Nolasco Beltrán

---

## Objetivo general

Desarrollar un prototipo funcional de DSS basado en inteligencia artificial explicable que permita introducir datos clínicos estructurados, estimar riesgo cardiovascular, activar reglas clínicas interpretables y generar recomendaciones preventivas para apoyar la toma de decisiones.

---

## Descripción del sistema

CardioDSS-AI combina tres componentes principales:

1. **Modelo predictivo basado en datos:** estima la probabilidad de riesgo cardiovascular a partir de variables clínicas.
2. **Motor de reglas IF-THEN:** activa alertas clínicas y justifica la decisión del sistema.
3. **Capa explicativa y semántica:** presenta factores relevantes, recomendaciones, reglas activadas y una ontología ligera del dominio cardiovascular.

El sistema no sustituye el juicio médico profesional. Su función es servir como herramienta académica y demostrativa para apoyar la toma de decisiones en un escenario simulado.

---

## Tipo de DSS

El sistema se concibe como un DSS híbrido:

| Tipo de DSS | Aplicación en CardioDSS-AI |
|---|---|
| Data-Driven DSS | Usa datos clínicos estructurados para entrenar un modelo predictivo. |
| Model-Driven DSS | Utiliza regresión logística para estimar probabilidad de riesgo. |
| Knowledge-Driven DSS | Incorpora reglas clínicas IF-THEN y una ontología ligera. |

---

## Funcionalidades principales

La aplicación incluye las siguientes funcionalidades:

- Entrada clínica individual de pacientes.
- Predicción individual de riesgo cardiovascular.
- Cálculo de probabilidad estimada de riesgo.
- Clasificación del riesgo en bajo, moderado o alto.
- Activación de reglas clínicas interpretables.
- Generación de factores clínicos relevantes.
- Recomendaciones automáticas del DSS.
- Descarga de reporte DSS individual.
- Predicción masiva desde archivo CSV.
- Descarga de resultados de predicción masiva.
- Análisis descriptivo del dataset cardiovascular.
- Visualización de distribución de la variable objetivo.
- Consulta de métricas del modelo predictivo.
- Presentación de una ontología ligera del dominio cardiovascular.
- Advertencia ética y metodológica de uso.

---

## Variables clínicas utilizadas

El sistema trabaja con variables inspiradas en el Heart Disease Dataset:

| Variable | Descripción |
|---|---|
| age | Edad del paciente |
| sex | Sexo |
| cp | Tipo de dolor torácico |
| trestbps | Presión arterial en reposo |
| chol | Colesterol sérico |
| fbs | Glucosa en ayunas mayor a 120 mg/dl |
| restecg | Resultado electrocardiográfico |
| thalach | Frecuencia cardíaca máxima alcanzada |
| exang | Angina inducida por ejercicio |
| oldpeak | Depresión ST inducida por ejercicio |
| slope | Pendiente del segmento ST |
| ca | Número de vasos principales coloreados |
| thal | Resultado thal |
| target | Variable objetivo para entrenamiento |

---

## Estructura del proyecto

```text
dss_ia_streamlit/
│
├── app.py
├── README.md
├── requirements.txt
│
├── data/
│   ├── cardio_data.csv
│   ├── pacientes_nuevos.csv
│   └── datos_prueba.csv
│
├── models/
│   ├── cardio_model.pkl
│   ├── cardio_metrics.txt
│   └── modelo_dss.pkl
│
├── src/
│   ├── cardio_rules.py
│   ├── cardio_prediction.py
│   ├── cardio_train_model.py
│   ├── report_generator.py
│   ├── decision_rules.py
│   ├── prediction.py
│   └── train_model.py
│
├── assets/
│
└── venv/
