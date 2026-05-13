import joblib
import pandas as pd

from src.cardio_rules import motor_reglas_cardio


FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal"
]


def cargar_modelo_cardio(ruta_modelo="models/cardio_model.pkl"):
    """
    Carga el modelo predictivo entrenado de CardioDSS-AI.
    """
    modelo = joblib.load(ruta_modelo)
    return modelo


def construir_dataframe_paciente(paciente):
    """
    Convierte un diccionario de variables clínicas en un DataFrame
    compatible con el modelo entrenado.
    """
    datos = {col: paciente[col] for col in FEATURE_COLUMNS}
    return pd.DataFrame([datos], columns=FEATURE_COLUMNS)


def predecir_riesgo_cardio(paciente):
    """
    Predice el riesgo cardiovascular de un paciente.

    Devuelve:
    - clase_predicha: 0 o 1
    - probabilidad: probabilidad estimada de riesgo cardiovascular
    """
    modelo = cargar_modelo_cardio()
    df_paciente = construir_dataframe_paciente(paciente)

    clase_predicha = int(modelo.predict(df_paciente)[0])
    probabilidad = float(modelo.predict_proba(df_paciente)[0][1])

    return clase_predicha, probabilidad


def validar_columnas_cardio(df):
    """
    Verifica que el DataFrame tenga las columnas necesarias para el modelo.
    """
    columnas_faltantes = [col for col in FEATURE_COLUMNS if col not in df.columns]

    if columnas_faltantes:
        raise ValueError(
            "Faltan columnas requeridas en el archivo CSV: "
            + ", ".join(columnas_faltantes)
        )


def predecir_riesgo_masivo(df):
    """
    Realiza predicción masiva para varios pacientes.

    Recibe:
    - df: DataFrame con las variables clínicas requeridas.

    Devuelve:
    - DataFrame con predicción, probabilidad, nivel de riesgo,
      reglas activadas y recomendaciones.
    """
    validar_columnas_cardio(df)

    modelo = cargar_modelo_cardio()

    df_entrada = df[FEATURE_COLUMNS].copy()

    clases = modelo.predict(df_entrada)
    probabilidades = modelo.predict_proba(df_entrada)[:, 1]

    resultados = df.copy()
    resultados["clase_predicha"] = clases.astype(int)
    resultados["probabilidad_riesgo"] = probabilidades

    niveles = []
    reglas = []
    recomendaciones = []

    for i, fila in df_entrada.iterrows():
        paciente = fila.to_dict()
        probabilidad = float(probabilidades[list(df_entrada.index).index(i)])

        resultado_reglas = motor_reglas_cardio(paciente, probabilidad)

        niveles.append(resultado_reglas["nivel_riesgo"])
        reglas.append(" | ".join(resultado_reglas["reglas_activadas"]))
        recomendaciones.append(" | ".join(resultado_reglas["recomendaciones"]))

    resultados["nivel_riesgo"] = niveles
    resultados["reglas_activadas"] = reglas
    resultados["recomendaciones"] = recomendaciones

    return resultados
