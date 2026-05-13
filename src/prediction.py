import joblib
import pandas as pd


def cargar_modelo(ruta_modelo="models/modelo_dss.pkl"):
    """
    Carga el modelo entrenado desde la carpeta models.
    """
    modelo = joblib.load(ruta_modelo)
    return modelo


def predecir_nivel(edad, indicador_1, indicador_2, indicador_3):
    """
    Realiza una predicción usando el modelo entrenado.
    """
    modelo = cargar_modelo()

    datos_entrada = pd.DataFrame(
        [[edad, indicador_1, indicador_2, indicador_3]],
        columns=["edad", "indicador_1", "indicador_2", "indicador_3"]
    )

    prediccion = modelo.predict(datos_entrada)[0]

    return prediccion
