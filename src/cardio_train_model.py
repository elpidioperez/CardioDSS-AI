import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def entrenar_modelo_cardio():
    """
    Entrena un modelo predictivo para CardioDSS-AI usando datos clínicos estructurados.
    El modelo estima la probabilidad de riesgo cardiovascular.
    """

    # 1. Cargar dataset
    df = pd.read_csv("data/cardio_data.csv")

    # 2. Separar variables predictoras y variable objetivo
    X = df.drop(columns=["target"])
    y = df["target"]

    # 3. Definir variables numéricas para escalado
    numeric_features = [
        "age",
        "trestbps",
        "chol",
        "thalach",
        "oldpeak",
        "ca"
    ]

    # 4. Preprocesamiento
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features)
        ],
        remainder="passthrough"
    )

    # 5. Modelo base interpretable
    modelo = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42
                )
            )
        ]
    )

    # 6. División entrenamiento/prueba
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    # 7. Entrenamiento
    modelo.fit(X_train, y_train)

    # 8. Predicción
    y_pred = modelo.predict(X_test)
    y_prob = modelo.predict_proba(X_test)[:, 1]

    # 9. Métricas
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    matriz = confusion_matrix(y_test, y_pred)
    reporte = classification_report(y_test, y_pred, zero_division=0)

    # 10. Guardar modelo
    joblib.dump(modelo, "models/cardio_model.pkl")

    # 11. Guardar métricas en archivo de texto
    with open("models/cardio_metrics.txt", "w", encoding="utf-8") as f:
        f.write("Métricas del modelo CardioDSS-AI\n")
        f.write("--------------------------------\n")
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall: {recall:.4f}\n")
        f.write(f"F1-score: {f1:.4f}\n")
        f.write(f"AUC: {auc:.4f}\n\n")
        f.write("Matriz de confusión:\n")
        f.write(str(matriz))
        f.write("\n\nReporte de clasificación:\n")
        f.write(reporte)

    print("Modelo CardioDSS-AI entrenado y guardado correctamente.")
    print("--------------------------------")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"AUC: {auc:.4f}")
    print("--------------------------------")
    print("Matriz de confusión:")
    print(matriz)
    print("--------------------------------")
    print("Reporte de clasificación:")
    print(reporte)


if __name__ == "__main__":
    entrenar_modelo_cardio()
