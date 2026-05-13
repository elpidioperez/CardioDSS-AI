import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib


def entrenar_modelo():
    df = pd.read_csv("data/datos_prueba.csv")

    X = df[["edad", "indicador_1", "indicador_2", "indicador_3"]]
    y = df["nivel_real"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    modelo = DecisionTreeClassifier(
        max_depth=3,
        random_state=42
    )

    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    reporte = classification_report(y_test, y_pred)

    joblib.dump(modelo, "models/modelo_dss.pkl")

    print("Modelo entrenado y guardado correctamente.")
    print(f"Accuracy: {accuracy:.2f}")
    print("Reporte de clasificación:")
    print(reporte)


if __name__ == "__main__":
    entrenar_modelo()
