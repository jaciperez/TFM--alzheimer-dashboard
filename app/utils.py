"""Utilidades comunes de la aplicación: rutas, carga de datos, etiquetas y colores."""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
BASAL = PROCESSED / "oasis_basal.parquet"

# Orden y colores de los grupos (paleta Okabe-Ito, apta para daltonismo — RNF03)
GRUPOS = ["Cognitivamente normal", "Demencia muy leve", "Demencia leve o superior"]
COLORES = {
    "Cognitivamente normal": "#0072B2",
    "Demencia muy leve": "#E69F00",
    "Demencia leve o superior": "#CC79A7",
}

# Variables volumétricas: etiqueta y explicación para usuarios no técnicos
VARIABLES = {
    "hipocampo": ("Hipocampo",
                  "Estructura clave para la memoria. Es una de las primeras regiones afectadas "
                  "por la enfermedad de Alzheimer."),
    "entorrinal": ("Corteza entorrinal",
                   "Puerta de entrada de la información al hipocampo. Suele mostrar cambios "
                   "muy tempranos en la enfermedad."),
    "amigdala": ("Amígdala",
                 "Región implicada en las emociones y la memoria emocional, también afectada "
                 "en fases tempranas."),
    "ventriculos_laterales": ("Ventrículos laterales",
                              "Cavidades llenas de líquido. Aumentan de tamaño cuando se pierde "
                              "tejido cerebral a su alrededor."),
    "corteza": ("Corteza cerebral",
                "Capa externa del cerebro (sustancia gris cortical)."),
    "sustancia_blanca": ("Sustancia blanca",
                         "Conexiones entre las distintas regiones del cerebro."),
    "cerebro_total": ("Volumen cerebral total",
                      "Suma de sustancia gris y blanca. Refleja la atrofia cerebral global."),
}

AVISO = ("⚠️ Herramienta con fines exploratorios y divulgativos. "
         "No debe utilizarse para el diagnóstico de personas concretas.")


@st.cache_data
def cargar_basal() -> pd.DataFrame | None:
    """Carga el conjunto basal procesado (una sesión por participante)."""
    if not BASAL.exists():
        return None
    df = pd.read_parquet(BASAL)
    df["grupo_cdr"] = pd.Categorical(df["grupo_cdr"], categories=GRUPOS, ordered=True)
    return df


def requiere_datos(df):
    if df is None:
        st.error("No se encuentran los datos procesados de OASIS-3. "
                 "Ejecuta primero `python src/oasis_pipeline.py`.")
        st.stop()
