import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from src.cardio_prediction import predecir_riesgo_cardio, predecir_riesgo_masivo
from src.cardio_rules import motor_reglas_cardio
from src.report_generator import generar_reporte_individual


st.set_page_config(
    page_title="CardioDSS-AI",
    page_icon="❤️",
    layout="wide"
)


def interpretar_variable(nombre, valor):
    """
    Devuelve una interpretación simple para variables clínicas relevantes.
    """
    if nombre == "sex":
        return "Masculino" if valor == 1 else "Femenino"

    if nombre == "cp":
        opciones = {
            0: "Dolor torácico típico/asintomático codificado",
            1: "Dolor torácico atípico",
            2: "Dolor no anginoso",
            3: "Dolor torácico severo"
        }
        return opciones.get(valor, "No especificado")

    if nombre == "fbs":
        return "Sí" if valor == 1 else "No"

    if nombre == "restecg":
        opciones = {
            0: "Alteración electrocardiográfica",
            1: "Normal",
            2: "Hipertrofia ventricular probable"
        }
        return opciones.get(valor, "No especificado")

    if nombre == "exang":
        return "Sí" if valor == 1 else "No"

    if nombre == "slope":
        opciones = {
            0: "Pendiente descendente",
            1: "Pendiente plana",
            2: "Pendiente ascendente"
        }
        return opciones.get(valor, "No especificado")

    if nombre == "thal":
        opciones = {
            1: "Defecto fijo",
            2: "Normal",
            3: "Defecto reversible"
        }
        return opciones.get(valor, "No especificado")

    return valor


def construir_paciente_desde_formulario():
    """
    Captura las variables clínicas del paciente desde la interfaz.
    """
    st.subheader("Formulario clínico del paciente")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Edad del paciente", min_value=18, max_value=100, value=58)
        sex = st.selectbox(
            "Sexo",
            options=[0, 1],
            format_func=lambda x: "Femenino" if x == 0 else "Masculino"
        )
        cp = st.selectbox(
            "Tipo de dolor torácico",
            options=[0, 1, 2, 3],
            format_func=lambda x: {
                0: "0 - Típico/asintomático codificado",
                1: "1 - Dolor atípico",
                2: "2 - Dolor no anginoso",
                3: "3 - Dolor severo"
            }[x]
        )
        trestbps = st.number_input(
            "Presión arterial en reposo (mmHg)",
            min_value=80,
            max_value=220,
            value=145
        )

    with col2:
        chol = st.number_input(
            "Colesterol sérico (mg/dl)",
            min_value=100,
            max_value=600,
            value=260
        )
        fbs = st.selectbox(
            "Glucosa en ayunas > 120 mg/dl",
            options=[0, 1],
            format_func=lambda x: "No" if x == 0 else "Sí"
        )
        restecg = st.selectbox(
            "Resultado electrocardiográfico",
            options=[0, 1, 2],
            format_func=lambda x: {
                0: "0 - Alteración electrocardiográfica",
                1: "1 - Normal",
                2: "2 - Hipertrofia ventricular probable"
            }[x]
        )
        thalach = st.number_input(
            "Frecuencia cardíaca máxima alcanzada",
            min_value=60,
            max_value=230,
            value=135
        )

    with col3:
        exang = st.selectbox(
            "Angina inducida por ejercicio",
            options=[0, 1],
            format_func=lambda x: "No" if x == 0 else "Sí"
        )
        oldpeak = st.number_input(
            "Depresión ST inducida por ejercicio",
            min_value=0.0,
            max_value=10.0,
            value=2.1,
            step=0.1
        )
        slope = st.selectbox(
            "Pendiente del segmento ST",
            options=[0, 1, 2],
            format_func=lambda x: {
                0: "0 - Descendente",
                1: "1 - Plana",
                2: "2 - Ascendente"
            }[x]
        )
        ca = st.number_input(
            "Número de vasos principales coloreados",
            min_value=0,
            max_value=4,
            value=1
        )
        thal = st.selectbox(
            "Resultado thal",
            options=[1, 2, 3],
            format_func=lambda x: {
                1: "1 - Defecto fijo",
                2: "2 - Normal",
                3: "3 - Defecto reversible"
            }[x]
        )

    paciente = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }

    return paciente


st.sidebar.title("CardioDSS-AI")
st.sidebar.caption("Sistema de Soporte a la Decisión cardiovascular")

opcion = st.sidebar.radio(
    "Seleccione una sección:",
    [
        "Inicio",
        "Entrada clínica",
        "Evaluación individual",
        "Predicción masiva",
        "Análisis del dataset",
        "Motor de reglas",
        "Métricas del modelo",
        "Ontología ligera",
        "Acerca del proyecto"
    ]
)


if opcion == "Inicio":
    st.title("CardioDSS-AI")
    st.subheader(
        "Sistema de Soporte a la Decisión basado en IA explicable "
        "para la evaluación temprana del riesgo cardiovascular"
    )

    st.write("""
    CardioDSS-AI es un prototipo funcional de Sistema de Soporte a la Decisión
    orientado a apoyar al profesional de salud en la evaluación temprana del riesgo
    cardiovascular.

    El sistema combina tres componentes principales:

    1. Un modelo predictivo entrenado con datos clínicos estructurados.
    2. Un motor de reglas clínicas IF-THEN.
    3. Una capa explicativa que presenta factores relevantes, reglas activadas
       y recomendaciones preventivas.
    """)

    st.info(
        "Este sistema es un prototipo académico. No sustituye el diagnóstico médico "
        "ni la valoración profesional."
    )

    st.write("### Sustentantes")
    st.write("- Elpidio Antonio Pérez Vargas")
    st.write("- Antonia Nolasco Beltrán")

    st.write("### Componentes del DSS")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Tipo de DSS", "Híbrido")
        st.caption("Data-Driven + Knowledge-Driven + Model-Driven")

    with col2:
        st.metric("Modelo IA", "Regresión logística")
        st.caption("Modelo base interpretable")

    with col3:
        st.metric("Salida", "Riesgo cardiovascular")
        st.caption("Bajo, Moderado o Alto")


elif opcion == "Entrada clínica":
    st.title("Entrada clínica del paciente")

    st.write("""
    Complete los datos clínicos estructurados del paciente. Estos valores serán
    utilizados por el modelo predictivo y por el motor de reglas clínicas.
    """)

    paciente = construir_paciente_desde_formulario()

    if st.button("Guardar datos clínicos"):
        st.session_state["paciente_cardio"] = paciente
        st.success("Datos clínicos guardados correctamente.")

    st.write("### Datos capturados")
    df_paciente = pd.DataFrame([paciente])
    st.dataframe(df_paciente)


elif opcion == "Evaluación individual":
    st.title("Evaluación individual del riesgo cardiovascular")

    if "paciente_cardio" not in st.session_state:
        st.warning("Primero debe completar y guardar los datos en la sección Entrada clínica.")
    else:
        paciente = st.session_state["paciente_cardio"]

        clase_predicha, probabilidad = predecir_riesgo_cardio(paciente)
        resultado_reglas = motor_reglas_cardio(paciente, probabilidad)

        nivel_riesgo = resultado_reglas["nivel_riesgo"]
        reglas_activadas = resultado_reglas["reglas_activadas"]
        factores_relevantes = resultado_reglas["factores_relevantes"]
        recomendaciones = resultado_reglas["recomendaciones"]

        st.subheader("Resumen de decisión")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Clase predicha", clase_predicha)
            st.caption("0 = ausencia / 1 = presencia de riesgo")

        with col2:
            st.metric("Probabilidad estimada", f"{probabilidad:.2%}")

        with col3:
            st.metric("Nivel de riesgo DSS", nivel_riesgo)

        if nivel_riesgo == "Alto":
            st.error("Resultado: Riesgo cardiovascular alto.")
        elif nivel_riesgo == "Moderado":
            st.warning("Resultado: Riesgo cardiovascular moderado.")
        else:
            st.success("Resultado: Riesgo cardiovascular bajo.")

        st.write("### Reglas clínicas activadas")
        for regla in reglas_activadas:
            st.write(f"- {regla}")

        st.write("### Factores clínicos relevantes")
        for factor in factores_relevantes:
            st.write(f"- {factor}")

        st.write("### Recomendaciones del DSS")
        for rec in recomendaciones:
            st.write(f"- {rec}")

        st.write("### Datos clínicos evaluados")

        datos_mostrados = []
        for clave, valor in paciente.items():
            datos_mostrados.append(
                {
                    "Variable": clave,
                    "Valor": valor,
                    "Interpretación": interpretar_variable(clave, valor)
                }
            )

        st.dataframe(pd.DataFrame(datos_mostrados))

        st.write("### Reporte DSS individual")

        reporte = generar_reporte_individual(
            paciente=paciente,
            clase_predicha=clase_predicha,
            probabilidad=probabilidad,
            resultado_reglas=resultado_reglas
        )

        st.download_button(
            label="Descargar reporte DSS individual",
            data=reporte.encode("utf-8"),
            file_name="reporte_individual_cardiodss_ai.txt",
            mime="text/plain"
        )

        st.write("### Interpretación del resultado")
        st.info(
            "La decisión se obtiene mediante la combinación de la probabilidad estimada "
            "por el modelo predictivo y las reglas clínicas activadas. El usuario experto "
            "conserva la responsabilidad final de interpretar el resultado y decidir la acción clínica."
        )

        st.write("### Advertencia metodológica")
        st.caption(
            "El modelo fue entrenado con una base cardiovascular de prueba. "
            "Los resultados deben interpretarse como demostración funcional del DSS IA, "
            "no como validación clínica definitiva."
        )


elif opcion == "Predicción masiva":
    st.title("Predicción masiva de riesgo cardiovascular")

    st.write("""
    Esta sección permite cargar un archivo CSV con varios pacientes y aplicar
    automáticamente el modelo predictivo y el motor de reglas clínicas de
    CardioDSS-AI.

    El archivo debe contener las siguientes columnas:

    age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
    """)

    archivo = st.file_uploader(
        "Cargue un archivo CSV con pacientes nuevos",
        type=["csv"]
    )

    usar_ejemplo = st.checkbox(
        "Usar archivo de ejemplo incluido en el proyecto",
        value=True
    )

    try:
        if usar_ejemplo:
            df_nuevos = pd.read_csv("data/pacientes_nuevos.csv")
            st.info("Se está utilizando el archivo de ejemplo: data/pacientes_nuevos.csv")
        elif archivo is not None:
            df_nuevos = pd.read_csv(archivo)
            st.info("Archivo cargado correctamente.")
        else:
            df_nuevos = None
            st.warning("Cargue un archivo CSV o active la opción de ejemplo.")

        if df_nuevos is not None:
            st.subheader("Datos cargados")
            st.dataframe(df_nuevos)

            if st.button("Ejecutar predicción masiva"):
                resultados = predecir_riesgo_masivo(df_nuevos)

                st.subheader("Resultados de predicción masiva")
                st.dataframe(resultados)

                st.subheader("Resumen de riesgos detectados")
                conteo_riesgos = resultados["nivel_riesgo"].value_counts()
                st.bar_chart(conteo_riesgos)

                total = len(resultados)
                alto = int((resultados["nivel_riesgo"] == "Alto").sum())
                moderado = int((resultados["nivel_riesgo"] == "Moderado").sum())
                bajo = int((resultados["nivel_riesgo"] == "Bajo").sum())

                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("Pacientes evaluados", total)

                with col2:
                    st.metric("Riesgo alto", alto)

                with col3:
                    st.metric("Riesgo moderado", moderado)

                with col4:
                    st.metric("Riesgo bajo", bajo)

                csv_resultados = resultados.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="Descargar resultados en CSV",
                    data=csv_resultados,
                    file_name="resultados_cardiodss_ai.csv",
                    mime="text/csv"
                )

                st.caption(
                    "Los resultados corresponden a una demostración funcional del DSS. "
                    "No constituyen diagnóstico clínico definitivo."
                )

    except Exception as e:
        st.error(f"Ocurrió un error durante la predicción masiva: {e}")


elif opcion == "Análisis del dataset":
    st.title("Análisis del dataset cardiovascular")

    try:
        df = pd.read_csv("data/cardio_data.csv")

        st.write("""
        Esta sección permite revisar la base de datos utilizada para entrenar
        el modelo predictivo del prototipo CardioDSS-AI.
        """)

        st.subheader("Vista previa del dataset")
        st.dataframe(df)

        st.subheader("Indicadores generales")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Registros", len(df))

        with col2:
            st.metric("Variables predictoras", len(df.columns) - 1)

        with col3:
            st.metric("Casos con target = 1", int(df["target"].sum()))

        st.subheader("Estadísticas descriptivas")
        st.dataframe(df.describe())

        st.subheader("Distribución de la variable objetivo")
        conteo = df["target"].value_counts().sort_index()
        st.bar_chart(conteo)

        st.subheader("Promedio de variables clínicas por clase")
        promedio = df.groupby("target")[["age", "trestbps", "chol", "thalach", "oldpeak"]].mean()
        st.dataframe(promedio)

        fig, ax = plt.subplots()
        promedio.plot(kind="bar", ax=ax)
        ax.set_xlabel("Target")
        ax.set_ylabel("Promedio")
        ax.set_title("Promedios clínicos según presencia de riesgo")
        st.pyplot(fig)

    except FileNotFoundError:
        st.error("No se encontró el archivo data/cardio_data.csv.")
    except Exception as e:
        st.error(f"Ocurrió un error al cargar el dataset: {e}")


elif opcion == "Motor de reglas":
    st.title("Motor de reglas clínicas IF-THEN")

    st.write("""
    El motor de reglas complementa al modelo predictivo y permite justificar
    la decisión con conocimiento clínico explícito. Esta capa fortalece la
    interpretabilidad del DSS y evita que la salida dependa únicamente de una
    predicción opaca.
    """)

    reglas = [
        ["R1", "SI probabilidad >= 0.70", "Clasificar como riesgo alto"],
        ["R2", "SI 0.40 <= probabilidad < 0.70", "Clasificar como riesgo moderado"],
        ["R3", "SI probabilidad < 0.40", "Clasificar como riesgo bajo"],
        ["R4", "SI presión arterial >= 140 mmHg", "Activar alerta de presión elevada"],
        ["R5", "SI colesterol >= 240 mg/dl", "Activar alerta de riesgo lipídico"],
        ["R6", "SI angina inducida por ejercicio = Sí", "Sugerir evaluación cardiológica"],
        ["R7", "SI edad >= 55 y colesterol >= 240", "Priorizar intervención preventiva"],
        ["R8", "SI riesgo alto y múltiples evidencias", "Generar reporte destacado"]
    ]

    df_reglas = pd.DataFrame(reglas, columns=["ID", "Condición", "Acción DSS"])
    st.dataframe(df_reglas)


elif opcion == "Métricas del modelo":
    st.title("Métricas del modelo predictivo")

    st.write("""
    Esta sección muestra las métricas generadas durante el entrenamiento del
    modelo cardiovascular. En una versión avanzada, estas métricas deberían
    calcularse con una base más amplia y validación externa.
    """)

    try:
        with open("models/cardio_metrics.txt", "r", encoding="utf-8") as f:
            metricas = f.read()

        st.text(metricas)

    except FileNotFoundError:
        st.error(
            "No se encontró el archivo models/cardio_metrics.txt. "
            "Ejecute primero: python src/cardio_train_model.py"
        )


elif opcion == "Ontología ligera":
    st.title("Ontología ligera del dominio cardiovascular")

    st.write("""
    La ontología ligera organiza los conceptos centrales del dominio clínico.
    En este prototipo se presenta como una representación conceptual que puede
    implementarse posteriormente en OWL, RDF, Protégé, OWLReady2 o RDFLib.
    """)

    st.subheader("Clases principales")
    clases = [
        "Paciente",
        "VariableClinica",
        "FactorDeRiesgo",
        "ResultadoPredictivo",
        "NivelRiesgo",
        "Recomendacion",
        "Evidencia"
    ]

    for clase in clases:
        st.write(f"- {clase}")

    st.subheader("Relaciones conceptuales")
    relaciones = [
        ["Paciente", "tiene", "VariableClinica"],
        ["Paciente", "presenta", "FactorDeRiesgo"],
        ["ModeloPredictivo", "genera", "ResultadoPredictivo"],
        ["ResultadoPredictivo", "determina", "NivelRiesgo"],
        ["ReglaClinica", "justifica", "Evidencia"],
        ["NivelRiesgo", "requiere", "Recomendacion"]
    ]

    st.dataframe(pd.DataFrame(relaciones, columns=["Sujeto", "Relación", "Objeto"]))

    st.subheader("Fragmento conceptual tipo RDF/Turtle")
    st.code(
        """
:Paciente_001 rdf:type :Paciente .
:Paciente_001 :presionSistolica "145"^^xsd:integer .
:Paciente_001 :colesterol "260"^^xsd:integer .
:Paciente_001 :probabilidadRiesgo "0.9399"^^xsd:decimal .
:Paciente_001 :tieneFactorDeRiesgo :Hipertension .
:Paciente_001 :tieneFactorDeRiesgo :Hipercolesterolemia .
:Paciente_001 :generaResultado :Riesgo_Alto .
:Riesgo_Alto :requiereRecomendacion :EvaluacionClinicaPrioritaria .
        """,
        language="turtle"
    )


elif opcion == "Acerca del proyecto":
    st.title("Acerca del proyecto")

    st.write("""
    CardioDSS-AI es un prototipo académico desarrollado como proyecto final
    para la asignatura Sistemas de Apoyo a la Decisión y Semántica Web,
    en el marco del Doctorado en Inteligencia Artificial y Aprendizaje Automático.

    El sistema responde a una arquitectura DSS híbrida: Data-Driven, porque
    utiliza datos clínicos estructurados; Model-Driven, porque incorpora un
    modelo predictivo; y Knowledge-Driven, porque integra reglas clínicas y una
    ontología ligera del dominio cardiovascular.
    """)

    st.write("### Sustentantes")
    st.write("- Elpidio Antonio Pérez Vargas")
    st.write("- Antonia Nolasco Beltrán")

    st.write("### Tecnologías utilizadas")
    st.write("- Python")
    st.write("- Streamlit")
    st.write("- Pandas")
    st.write("- Scikit-learn")
    st.write("- Matplotlib")
    st.write("- Joblib")

    st.write("### Limitación ética y clínica")
    st.warning(
        "Este sistema es exclusivamente académico y demostrativo. "
        "No debe utilizarse para diagnóstico clínico real ni para tomar decisiones "
        "médicas sin supervisión profesional."
    )
