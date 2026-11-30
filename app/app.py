"""Punto de entrada de la aplicación: python -m streamlit run app/app.py"""
import streamlit as st

st.set_page_config(page_title="Alzheimer · Dashboard", page_icon="🧠", layout="wide")

paginas = [
    st.Page("paginas/inicio.py", title="Inicio", icon="🏠", default=True),
    st.Page("paginas/panorama_epidemiologico.py", title="Panorama epidemiológico", icon="🌍"),
    st.Page("paginas/explorador_neuroimagen.py", title="Explorador de neuroimagen", icon="🩻"),
    st.Page("paginas/analisis_comparativo.py", title="Análisis comparativo", icon="📊"),
]
st.navigation(paginas).run()
