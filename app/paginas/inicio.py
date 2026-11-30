import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import AVISO, cargar_basal


st.title("🧠 Dashboard de neuroimagen y epidemiología del Alzheimer")
st.markdown(
    "Esta herramienta permite explorar, sin necesidad de conocimientos de programación, "
    "los cambios cerebrales asociados a la enfermedad de Alzheimer y su impacto en la "
    "población mundial."
)
st.info(AVISO)

st.subheader("¿Qué puedes hacer aquí?")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("#### 🌍 Panorama epidemiológico")
    st.markdown("Evolución de la mortalidad por enfermedad de Alzheimer y otras demencias "
                "en el mundo, por país y año.")
with c2:
    st.markdown("#### 🩻 Explorador de neuroimagen")
    st.markdown("Cortes de resonancia magnética de un control sano y de un paciente, "
                "con las estructuras clave señaladas.")
with c3:
    st.markdown("#### 📊 Análisis comparativo")
    st.markdown("Comparación de los volúmenes cerebrales entre grupos de gravedad clínica "
                "y resultados de un modelo de clasificación.")

st.caption("Usa el menú lateral para navegar entre los módulos.")

st.subheader("Fuentes de datos")
st.markdown(
    "- **OASIS-3** (Knight ADRC, Washington University in St. Louis): resonancias magnéticas, "
    "volúmenes cerebrales calculados con FreeSurfer y evaluaciones clínicas (CDR, MMSE).\n"
    "- **Organización Mundial de la Salud**, *Global Health Estimates*, a través de "
    "Our World in Data: indicadores de mortalidad por país."
)

df = cargar_basal()
if df is not None:
    st.subheader("Datos de OASIS-3 utilizados")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Participantes", f"{len(df):,}".replace(",", "."))
    m2.metric("Cognitivamente normales", int((df["CDRTOT"] == 0).sum()))
    m3.metric("Demencia muy leve (CDR 0,5)", int((df["CDRTOT"] == 0.5).sum()))
    m4.metric("Demencia leve o superior (CDR ≥ 1)", int((df["CDRTOT"] >= 1).sum()))

st.subheader("Limitaciones")
st.markdown(
    "- Los participantes de OASIS-3 proceden de un único centro de Estados Unidos.\n"
    "- Los grupos se definen con la escala clínica CDR, no con biomarcadores de amiloide o tau.\n"
    "- Los resultados describen grupos de personas; no permiten sacar conclusiones sobre "
    "un individuo concreto."
)

st.divider()
st.caption(
    "Trabajo Fin de Máster · Máster en Análisis y Visualización de Datos Masivos (UNIR) · "
    "Jacinto Javier Pérez Oller. Data were provided by OASIS-3: Longitudinal Multimodal "
    "Neuroimaging (Principal Investigators: T. Benzinger, D. Marcus, J. Morris)."
)
