import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROCESSED = Path(__file__).resolve().parents[2] / "data" / "processed"

st.title("🌍 Panorama epidemiológico")
st.markdown("Impacto de la enfermedad de Alzheimer y otras demencias en el mundo, "
            "según las estimaciones de la Organización Mundial de la Salud.")


@st.cache_data
def cargar():
    ruta = PROCESSED / "epi.parquet"
    if not ruta.exists():
        return None, None
    meta = json.loads((PROCESSED / "epi_meta.json").read_text(encoding="utf-8"))
    return pd.read_parquet(ruta), meta


df, meta = cargar()
if df is None:
    st.error("No se encuentran los datos epidemiológicos. Ejecuta `python src/epi_pipeline.py`.")
    st.stop()

NOMBRES = {"tasa_mortalidad": "Tasa de mortalidad (por 100.000 habitantes)",
           "muertes": "Número de muertes"}

# ---------------------------------------------------------------------------
# Controles
# ---------------------------------------------------------------------------
st.sidebar.header("Opciones")
indicador = st.sidebar.selectbox("Indicador", list(meta), format_func=lambda k: NOMBRES.get(k, k))
datos = df[df["indicador"] == indicador]
anios = sorted(datos["anio"].unique())
anio = st.sidebar.select_slider("Año", options=anios, value=anios[-1])
m = meta[indicador]
etiqueta = NOMBRES.get(indicador, m["titulo"])

with st.expander("ℹ️ Sobre este indicador"):
    st.markdown(f"**{m['titulo']}**  \n{m['subtitulo']}  \n"
                f"Unidad: {m['unidad']} · Periodo: {m['periodo']}  \nFuente: {m['fuente']}")
    if indicador == "tasa_mortalidad":
        st.markdown("La **tasa** indica cuántas personas mueren por esta causa por cada 100.000 "
                    "habitantes. Permite comparar países de distinto tamaño. Hay que tener en cuenta "
                    "que los países con poblaciones más envejecidas tienden a tener tasas más altas, "
                    "porque la demencia es mucho más frecuente a edades avanzadas.")
    else:
        st.markdown("El **número de muertes** refleja el volumen total de casos, que depende tanto "
                    "del riesgo como del tamaño y la edad de la población.")

paises = datos[datos["tipo"] == "País"]
mundo = datos[(datos["tipo"] == "Mundo") & (datos["anio"] == anio)]
if not mundo.empty:
    st.metric(f"Mundo · {anio}", f"{mundo['valor'].iloc[0]:,.1f}".replace(",", "X").replace(".", ",").replace("X", "."))

tab1, tab2, tab3 = st.tabs(["Mapa mundial", "Evolución temporal", "Comparación entre países"])

# ---------------------------------------------------------------------------
# RF01 · Mapa
# ---------------------------------------------------------------------------
with tab1:
    sel = paises[paises["anio"] == anio]
    fig = px.choropleth(sel, locations="codigo", color="valor", hover_name="entidad",
                        color_continuous_scale="Viridis", labels={"valor": etiqueta})
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0),
                      geo=dict(showframe=False, projection_type="natural earth"))
    st.plotly_chart(fig, width="stretch")
    st.markdown("**Cómo leer este mapa:** cuanto más claro (amarillo) es el color de un país, mayor es "
                "el valor del indicador. Pasa el ratón por encima de un país para ver su valor exacto. "
                "Los países en blanco no tienen datos.")

# ---------------------------------------------------------------------------
# RF02 · Evolución temporal
# ---------------------------------------------------------------------------
with tab2:
    opciones = sorted(datos[datos["tipo"].isin(["País", "Mundo"])]["entidad"].unique())
    defecto = [p for p in ["World", "Spain", "Japan", "United States", "Nigeria"] if p in opciones]
    elegidos = st.multiselect("Países", opciones, default=defecto)
    evo = datos[datos["entidad"].isin(elegidos)]
    fig = px.line(evo, x="anio", y="valor", color="entidad", markers=True,
                  labels={"anio": "Año", "valor": etiqueta, "entidad": ""})
    fig.update_layout(height=480, legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
    st.markdown("**Cómo leer este gráfico:** cada línea muestra cómo ha cambiado el indicador a lo "
                "largo del tiempo en un país. Una línea ascendente indica un aumento, que puede deberse "
                "tanto a un mayor riesgo como al envejecimiento de la población.")

# ---------------------------------------------------------------------------
# RF04 · Clasificación de países
# ---------------------------------------------------------------------------
with tab3:
    n = st.slider("Número de países", 5, 30, 15)
    orden = st.radio("Mostrar", ["Valores más altos", "Valores más bajos"], horizontal=True)
    sel = paises[paises["anio"] == anio].sort_values("valor", ascending=(orden == "Valores más bajos")).head(n)
    destacar = st.selectbox("Destacar un país", ["(ninguno)"] + sorted(paises["entidad"].unique()),
                            index=0)
    sel = sel.iloc[::-1]
    colores = ["#D55E00" if e == destacar else "#0072B2" for e in sel["entidad"]]
    fig = px.bar(sel, x="valor", y="entidad", orientation="h",
                 labels={"valor": etiqueta, "entidad": ""})
    fig.update_traces(marker_color=colores)
    fig.update_layout(height=max(350, 28 * n))
    st.plotly_chart(fig, width="stretch")
    if destacar != "(ninguno)":
        fila = paises[(paises["entidad"] == destacar) & (paises["anio"] == anio)]
        if not fila.empty:
            rank = (paises[paises["anio"] == anio]["valor"] > fila["valor"].iloc[0]).sum() + 1
            st.info(f"**{destacar}** ocupa el puesto **{rank}** de {paises[paises['anio'] == anio]['entidad'].nunique()} "
                    f"países en {anio}, con un valor de {fila['valor'].iloc[0]:,.1f}.")

st.caption(f"Fuente: {m['fuente']}. Datos procesados por Our World in Data.")
