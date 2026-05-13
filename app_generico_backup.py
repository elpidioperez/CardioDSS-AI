import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from src.decision_rules import calcular_puntaje, clasificar_nivel
from src.prediction import predecir_nivel

st.set_page_config(
    page_title="DSS IA",
    page_icon="🤖",
    layout="wide"
)

st.sidebar.title("Menú del DSS IA")
opcion = st.sidebar.radio(
    "Seleccione una sección:",
    [
        "Inicio",
        "Entrada de datos",
        "Carga y análisis de datos",
        "Resultado del DSS",
        "Acerca del proyecto"
    ]
)

if opcion == "Inicio":
    st.title("Sistema de Soporte a la Decisión basado en IA")
    st.subheader("Prototipo funcional desarrollado en Streamlit")

    st.write("""
    Este prototipo representa la parte funcional inicial de un Sistema de Soporte
    a la Decisión basado en Inteligencia Artificial.

    El sistema permite introducir datos, analizar indicadores, cargar una base
    de datos de prueba, aplicar reglas de decisión y generar una predicción
    mediante un modelo de IA.
    """)

    st.success("El DSS IA está funcionando correctamente.")


elif opcion == "Entrada de datos":
    st.title("Entrada de datos")

    st.write("Introduzca los valores requeridos para que el sistema genere una recomendación.")

    edad = st.number_input("Edad", min_value=0, max_value=120, value=25)
    indicador_1 = st.slider("Indicador 1", 0, 100, 50)
    indicador_2 = st.slider("Indicador 2", 0, 100, 50)
    indicador_3 = st.slider("Indicador 3", 0, 100, 50)

    puntaje = calcular_puntaje(indicador_1, indicador_2, indicador_3)

    st.session_state["edad"] = edad
    st.session_state["indicador_1"] = indicador_1
    st.session_state["indicador_2"] = indicador_2
    st.session_state["indicador_3"] = indicador_3
    st.session_state["puntaje"] = puntaje

    st.info(f"Puntaje calculado: {puntaje:.2f}")


elif opcion == "Carga y análisis de datos":
    st.title("Carga y análisis de datos")

    st.write("""
    En esta sección se carga una base de datos de prueba para visualizar
    los registros, calcular estadísticas descriptivas y analizar la distribución
    de los niveles de riesgo o prioridad.
    """)

    try:
        df = pd.read_csv("data/datos_prueba.csv")

        st.subheader("Vista previa de la base de datos")
        st.dataframe(df)

        st.subheader("Estadísticas descriptivas")
        st.dataframe(df.describe())

        st.subheader("Distribución del nivel real")
        conteo_niveles = df["nivel_real"].value_counts()
        st.bar_chart(conteo_niveles)

        st.subheader("Promedio de indicadores por nivel real")
        promedio_por_nivel = df.groupby("nivel_real")[
            ["indicador_1", "indicador_2", "indicador_3"]
        ].mean()

        st.dataframe(promedio_por_nivel)

        fig, ax = plt.subplots()
        promedio_por_nivel.plot(kind="bar", ax=ax)
        ax.set_xlabel("Nivel real")
        ax.set_ylabel("Promedio")
        ax.set_title("Promedio de indicadores por nivel real")
        st.pyplot(fig)

    except FileNotFoundError:
        st.error("No se encontró el archivo data/datos_prueba.csv.")
    except Exception as e:
        st.error(f"Ocurrió un error al cargar los datos: {e}")


elif opcion == "Resultado del DSS":
    st.title("Resultado del DSS IA")

    if "puntaje" not in st.session_state:
        st.warning("Primero debe completar la sección Entrada de datos.")
    else:
        edad = st.session_state["edad"]
        indicador_1 = st.session_state["indicador_1"]
        indicador_2 = st.session_state["indicador_2"]
        indicador_3 = st.session_state["indicador_3"]
        puntaje = st.session_state["puntaje"]

        nivel_reglas, recomendacion, tipo_alerta = clasificar_nivel(puntaje)

        nivel_modelo = predecir_nivel(
            edad,
            indicador_1,
            indicador_2,
            indicador_3
        )

        st.subheader("Resumen de decisión")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Puntaje del sistema", f"{puntaje:.2f}")

        with col2:
            st.metric("Predicción del modelo IA", nivel_modelo)

        st.subheader(f"Nivel según reglas del DSS: {nivel_reglas}")

        if tipo_alerta == "error":
            st.error(recomendacion)
        elif tipo_alerta == "warning":
            st.warning(recomendacion)
        else:
            st.success(recomendacion)

        st.write("### Interpretación del resultado")

        if nivel_reglas == nivel_modelo:
            st.info(
                "El nivel estimado por las reglas del DSS coincide con la predicción "
                "del modelo de IA. Esto refuerza la consistencia interna del prototipo."
            )
        else:
            st.warning(
                "El nivel estimado por las reglas del DSS no coincide con la predicción "
                "del modelo de IA. En una versión avanzada, este caso requeriría revisión "
                "por parte de un experto o analista."
            )

        st.write("### Variables analizadas")
        st.write(f"Edad: {edad}")
        st.write(f"Indicador 1: {indicador_1}")
        st.write(f"Indicador 2: {indicador_2}")
        st.write(f"Indicador 3: {indicador_3}")

        st.write("### Advertencia metodológica")
        st.caption(
            "Este modelo fue entrenado con una base de datos de prueba pequeña. "
            "Por tanto, los resultados deben interpretarse como una demostración funcional "
            "del DSS IA y no como una validación predictiva definitiva."
        )


elif opcion == "Acerca del proyecto":
    st.title("Acerca del proyecto")

    st.write("""
    Este DSS IA forma parte de una propuesta académica desarrollada en Streamlit.

    El objetivo es construir una herramienta funcional que permita apoyar la
    toma de decisiones mediante indicadores, reglas de decisión y modelos de
    inteligencia artificial.

    En esta fase, el sistema incluye una base de datos de prueba, reglas de
    decisión, visualización de datos y un modelo predictivo inicial entrenado
    con scikit-learn.
    """)
