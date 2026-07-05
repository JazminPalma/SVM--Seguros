import json
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

st.set_page_config(page_title="Riesgo Actuarial - Seguros", page_icon="🩺", layout="centered")


@st.cache_resource
def cargar_modelo():
    modelo = joblib.load(MODEL_DIR / "kmeans_riesgo_actuarial.pkl")
    with open(MODEL_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    mapa_riesgo = {int(k): v for k, v in metadata["mapa_riesgo"].items()}
    return modelo, metadata, mapa_riesgo


@st.cache_data
def cargar_datos_clusters():
    return pd.read_csv(OUTPUT_DIR / "insurance_con_clusters.csv")


modelo_completo, metadata, mapa_riesgo = cargar_modelo()
df_clusters = cargar_datos_clusters()

EXPLICACIONES = {
    "Bajo": "Cliente agrupado con perfiles de menor costo médico promedio.",
    "Medio": "Cliente agrupado con perfiles de costo y factores de riesgo intermedios.",
    "Alto": "Cliente agrupado con perfiles de mayor costo médico promedio y/o factores de riesgo relevantes.",
}

st.title("Riesgo Actuarial de Clientes de Seguros- Jeimy Palma")
st.write(
    "Esta aplicación usa un modelo de **K-Means** "
    "para asignar a un cliente nuevo un cluster de riesgo. "
)

st.header("Datos del cliente")

with st.form("formulario_cliente"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Edad", min_value=18, max_value=100, value=35)
        sex = st.selectbox("Sexo", ["male", "female"])
        bmi = st.number_input("BMI (índice de masa corporal)", min_value=10.0, max_value=60.0, value=27.0, step=0.1)
        children = st.number_input("Número de hijos", min_value=0, max_value=10, value=0)
    with col2:
        smoker = st.selectbox("¿Fumador?", ["no", "yes"])
        region = st.selectbox("Región", ["southwest", "southeast", "northwest", "northeast"])
        charges = st.number_input("Cargos médicos estimados (charges)", min_value=0.0, value=10000.0, step=100.0)

    enviado = st.form_submit_button("Evaluar riesgo")

if enviado:
    cliente = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region,
        "charges": charges,
    }])

    cluster = int(modelo_completo.predict(cliente)[0])
    riesgo = mapa_riesgo[cluster]
    explicacion = EXPLICACIONES[riesgo]

    color = {"Bajo": "green", "Medio": "orange", "Alto": "red"}[riesgo]

    st.subheader("Resultado")
    st.markdown(f"**Cluster asignado:** {cluster}")
    st.markdown(f"**Nivel de riesgo actuarial:** :{color}[**{riesgo}**]")
    st.info(explicacion)

st.divider()

st.header("Análisis de los clusters")

tab1, tab2, tab3 = st.tabs(["Resumen por cluster", "Distribución de cargos", "PCA"])

with tab1:
    resumen = pd.DataFrame(metadata["resumen_clusters"])
    resumen["riesgo_actuarial"] = resumen["cluster"].map(mapa_riesgo)
    st.dataframe(resumen, use_container_width=True)
    st.caption(f"Silhouette score del modelo K-Means: **{metadata['silhouette_score']}**")

with tab2:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=df_clusters, x="riesgo_actuarial", y="charges",
                order=["Bajo", "Medio", "Alto"], ax=ax)
    ax.set_title("Cargos médicos por nivel de riesgo")
    ax.set_xlabel("Riesgo actuarial")
    ax.set_ylabel("Cargos médicos (charges)")
    st.pyplot(fig)

with tab3:
    pca_path = OUTPUT_DIR / "pca_clusters.csv"
    if pca_path.exists():
        df_pca = pd.read_csv(pca_path)
        fig2, ax2 = plt.subplots(figsize=(7, 5))
        sns.scatterplot(data=df_pca, x="PC1", y="PC2", hue="riesgo",
                         hue_order=["Bajo", "Medio", "Alto"], alpha=0.75, ax=ax2)
        ax2.set_title("Clusters K-Means visualizados con PCA")
        st.pyplot(fig2)
    else:
        st.write("No se encontró el archivo de PCA (outputs/pca_clusters.csv).")

