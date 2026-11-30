import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import AVISO, COLORES, GRUPOS, VARIABLES, cargar_basal, requiere_datos

st.set_page_config(page_title="Análisis comparativo", page_icon="📊", layout="wide")
st.title("📊 Análisis comparativo")
st.markdown("Compara los volúmenes cerebrales de los participantes de OASIS-3 según la "
            "gravedad clínica de su deterioro cognitivo, medida con la escala CDR.")
st.caption(AVISO)

df = cargar_basal()
requiere_datos(df)

with st.expander("ℹ️ ¿Cómo se han formado los grupos?"):
    st.markdown(
        "La **escala CDR** (*Clinical Dementia Rating*) valora la gravedad del deterioro "
        "cognitivo: **0** = normal, **0,5** = demencia muy leve, **1** = leve, **2** = moderada "
        "y **3** = grave.\n\n"
        "Los volúmenes se expresan como **porcentaje del volumen intracraneal**, para corregir "
        "las diferencias de tamaño de la cabeza entre personas (por ejemplo, entre hombres y mujeres)."
    )

# ---------------------------------------------------------------------------
# Controles
# ---------------------------------------------------------------------------
st.sidebar.header("Opciones")
var = st.sidebar.selectbox("Estructura cerebral", list(VARIABLES),
                           format_func=lambda v: VARIABLES[v][0])
normalizar = st.sidebar.toggle("Normalizar por volumen intracraneal", value=True)
grupos_sel = st.sidebar.multiselect("Grupos", GRUPOS, default=GRUPOS)

col = f"{var}_pct_icv" if normalizar else f"{var}_ml"
unidad = "% del volumen intracraneal" if normalizar else "ml"
etiqueta = VARIABLES[var][0]
datos = df[df["grupo_cdr"].isin(grupos_sel)]

st.info(f"**{etiqueta}.** {VARIABLES[var][1]}")

tab1, tab2, tab3 = st.tabs(["Distribución por grupo", "Efecto de la edad", "Mapa de participantes"])

# ---------------------------------------------------------------------------
# RF09 · Distribución por grupo
# ---------------------------------------------------------------------------
with tab1:
    fig = px.violin(datos, x="grupo_cdr", y=col, color="grupo_cdr", box=True, points=False,
                    category_orders={"grupo_cdr": GRUPOS}, color_discrete_map=COLORES,
                    labels={"grupo_cdr": "", col: f"{etiqueta} ({unidad})"})
    fig.update_layout(showlegend=False, height=480)
    st.plotly_chart(fig, width="stretch")

    resumen = (datos.groupby("grupo_cdr", observed=True)[col]
               .agg(n="size", media="mean", mediana="median", dt="std").round(3))
    st.dataframe(resumen, width="stretch")

    st.markdown(
        "**Cómo leer este gráfico:** cada forma muestra cómo se reparten los valores dentro de un "
        "grupo; es más ancha donde hay más personas. La caja central marca el 50 % central de los "
        "valores y la línea, la mediana. Si las formas están desplazadas hacia abajo en los grupos "
        "con demencia, indica que esa estructura es, en general, más pequeña en esos grupos."
    )

# ---------------------------------------------------------------------------
# RF10 · Edad frente a volumen
# ---------------------------------------------------------------------------
with tab2:
    fig = px.scatter(datos, x="edad_rm", y=col, color="grupo_cdr", opacity=0.45,
                     category_orders={"grupo_cdr": GRUPOS}, color_discrete_map=COLORES,
                     labels={"edad_rm": "Edad (años)", col: f"{etiqueta} ({unidad})",
                             "grupo_cdr": "Grupo"})
    for g in grupos_sel:
        sub = datos[datos["grupo_cdr"] == g].dropna(subset=["edad_rm", col])
        if len(sub) > 10:
            m, b = np.polyfit(sub["edad_rm"], sub[col], 1)
            xs = np.linspace(sub["edad_rm"].min(), sub["edad_rm"].max(), 50)
            fig.add_trace(go.Scatter(x=xs, y=m * xs + b, mode="lines", name=f"Tendencia · {g}",
                                     line=dict(color=COLORES[g], width=3)))
    fig.update_layout(height=520, legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "**Cómo leer este gráfico:** cada punto es un participante. Las líneas muestran la tendencia "
        "de cada grupo con la edad. En todas las personas el cerebro pierde volumen al envejecer, "
        "pero si la línea de los grupos con demencia queda **por debajo** de la de los controles a "
        "la misma edad, la diferencia no se explica solo por la edad."
    )

# ---------------------------------------------------------------------------
# RF11 · Reducción de dimensionalidad
# ---------------------------------------------------------------------------
FEATURES = [f"{v}_pct_icv" for v in VARIABLES]


@st.cache_data
def proyectar(data: pd.DataFrame, metodo: str) -> pd.DataFrame:
    X = StandardScaler().fit_transform(data[FEATURES])
    if metodo == "PCA":
        modelo = PCA(n_components=2, random_state=42)
        Z = modelo.fit_transform(X)
        var_exp = modelo.explained_variance_ratio_
    else:
        Z = TSNE(n_components=2, perplexity=30, random_state=42, init="pca").fit_transform(X)
        var_exp = None
    out = pd.DataFrame(Z, columns=["dim1", "dim2"], index=data.index)
    out["grupo_cdr"] = data["grupo_cdr"].values
    out.attrs["var_exp"] = var_exp
    return out


with tab3:
    metodo = st.radio("Método", ["PCA", "t-SNE"], horizontal=True)
    proj = proyectar(df.dropna(subset=FEATURES)[FEATURES + ["grupo_cdr"]], metodo)
    proj = proj[proj["grupo_cdr"].isin(grupos_sel)]
    ve = proj.attrs.get("var_exp")
    ejes = ({"dim1": f"Componente 1 ({ve[0]:.0%} de la variabilidad)",
             "dim2": f"Componente 2 ({ve[1]:.0%})"} if ve is not None
            else {"dim1": "Dimensión 1", "dim2": "Dimensión 2"})
    fig = px.scatter(proj, x="dim1", y="dim2", color="grupo_cdr", opacity=0.6,
                     category_orders={"grupo_cdr": GRUPOS}, color_discrete_map=COLORES,
                     labels={**ejes, "grupo_cdr": "Grupo"})
    fig.update_layout(height=540)
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "**Cómo leer este gráfico:** resume en dos dimensiones los siete volúmenes cerebrales de cada "
        "participante. Las personas con un perfil cerebral parecido aparecen cerca. Si los colores "
        "tienden a separarse en zonas distintas, significa que los volúmenes cerebrales contienen "
        "información útil para distinguir los grupos; si se mezclan, los grupos se solapan."
    )
    if metodo == "t-SNE":
        st.caption("t-SNE conserva bien qué puntos están cerca entre sí, pero las distancias "
                   "entre grupos lejanos y los ejes no tienen una interpretación directa.")
