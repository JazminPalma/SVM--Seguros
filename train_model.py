
from pathlib import Path
import json
import joblib

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, accuracy_score, precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.svm import SVC

RANDOM_STATE = 42
K_FINAL = 3

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

KMEANS_PATH = MODEL_DIR / "kmeans_riesgo_actuarial.pkl"
SVM_PATH = MODEL_DIR / "svm_riesgo_actuarial.pkl"
META_PATH = MODEL_DIR / "model_metadata.json"
CSV_CLUSTERS_PATH = OUTPUT_DIR / "insurance_con_clusters.csv"
SVM_RESULTS_PATH = OUTPUT_DIR / "svm_resultados_kernels.csv"


def main():
    # 2. Cargar datos
    df = pd.read_csv(BASE_DIR / "insurance.csv")

    # 3. Limpieza basica
    df_model = df.copy()
    for col in ["sex", "smoker", "region"]:
        df_model[col] = df_model[col].astype(str).str.strip().str.lower()
    df_model = df_model.drop_duplicates()

    # 5. Seleccion de variables
    numeric_features = ["age", "bmi", "children", "charges"]
    categorical_features = ["sex", "smoker", "region"]
    X = df_model[numeric_features + categorical_features].copy()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    # 8. Entrenamiento K-Means final
    kmeans = KMeans(n_clusters=K_FINAL, random_state=RANDOM_STATE, n_init=10)
    modelo_completo = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("kmeans", kmeans),
    ])
    clusters = modelo_completo.fit_predict(X)
    df_model["cluster"] = clusters

    score_final = silhouette_score(
        modelo_completo.named_steps["preprocessor"].transform(X), clusters
    )
    print("Silhouette score final:", round(score_final, 4))

    # 9. Interpretacion de clusters -> riesgo
    resumen_clusters = df_model.groupby("cluster").agg(
        cantidad_clientes=("cluster", "count"),
        edad_promedio=("age", "mean"),
        bmi_promedio=("bmi", "mean"),
        nijos_promedio=("children", "mean"),
        cargos_promedio=("charges", "mean"),
        cargos_mediana=("charges", "median"),
        cargos_maximos=("charges", "max"),
        porcentaje_fumadores=("smoker", lambda x: (x == "yes").mean() * 100),
    ).round(2)

    orden_riesgo = resumen_clusters.sort_values("cargos_promedio").index.tolist()
    mapa_riesgo = {
        orden_riesgo[0]: "Bajo",
        orden_riesgo[1]: "Medio",
        orden_riesgo[2]: "Alto",
    }
    df_model["riesgo_actuarial"] = df_model["cluster"].map(mapa_riesgo)

    # 10. PCA para visualizacion
    X_transformado = modelo_completo.named_steps["preprocessor"].transform(X)
    X_dense = X_transformado.toarray() if hasattr(X_transformado, "toarray") else X_transformado

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_dense)

    df_pca = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
    df_pca["cluster"] = df_model["cluster"].astype(str).values
    df_pca["riesgo"] = df_model["riesgo_actuarial"].values

    # 11. SVM sobre PC1/PC2 para practicar clasificacion
    X_svm = df_pca[["PC1", "PC2"]]
    y_svm = df_model["riesgo_actuarial"]

    X_train, X_test, y_train, y_test = train_test_split(
        X_svm, y_svm, test_size=0.30, random_state=RANDOM_STATE, stratify=y_svm
    )

    kernels = {
        "linear": {"kernel": "linear", "C": 1},
        "poly": {"kernel": "poly", "C": 1, "degree": 3, "gamma": "scale"},
        "rbf": {"kernel": "rbf", "C": 1, "gamma": "scale"},
        "sigmoid": {"kernel": "sigmoid", "C": 1, "gamma": "scale"},
    }

    svm_models, svm_results = {}, []
    for name, params in kernels.items():
        svm = SVC(**params, random_state=RANDOM_STATE)
        svm.fit(X_train, y_train)
        y_pred = svm.predict(X_test)
        svm_models[name] = svm
        svm_results.append({
            "kernel": name,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        })

    svm_results_df = pd.DataFrame(svm_results).round(3)
    print(svm_results_df)

    # 13. Guardar artefactos
    metadata = {
        "nombre_modelo": "K-means + SVM para riesgo actuarial",
        "tipo_modelo": "Clustering no supervisado + clasificacion supervisada didactica",
        "n_clusters": K_FINAL,
        "silhouette_score": round(float(score_final), 4),
        "variables_numericas": numeric_features,
        "variables_categoricas": categorical_features,
        "mapa_riesgo": {str(k): v for k, v in mapa_riesgo.items()},
        "svm_kernels": list(svm_models.keys()),
        "resumen_clusters": resumen_clusters.reset_index().to_dict(orient="records"),
        "pca_varianza_explicada": [float(v) for v in pca.explained_variance_ratio_],
        "archivos_generados": [
            str(KMEANS_PATH.name), str(SVM_PATH.name), str(META_PATH.name),
            str(CSV_CLUSTERS_PATH.name), str(SVM_RESULTS_PATH.name),
        ],
    }

    joblib.dump(modelo_completo, KMEANS_PATH)
    joblib.dump(svm_models, SVM_PATH)
    df_model.to_csv(CSV_CLUSTERS_PATH, index=False)
    svm_results_df.to_csv(SVM_RESULTS_PATH, index=False)
    df_pca.to_csv(OUTPUT_DIR / "pca_clusters.csv", index=False)

    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4)

    print("\nArchivos guardados correctamente:")
    for ruta in [KMEANS_PATH, SVM_PATH, META_PATH, CSV_CLUSTERS_PATH, SVM_RESULTS_PATH]:
        print("-", ruta)


if __name__ == "__main__":
    main()
