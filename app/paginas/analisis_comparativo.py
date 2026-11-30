import sys
from pathlib import Path

import json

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

tab1, tab2, tab3, tab4 = st.tabs(["Distribución por grupo", "Efecto de la edad", "Mapa de participantes", "Modelo de clasificación"])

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


# ---------------------------------------------------------------------------
# RF12 · RF13 · Modelo de clasificación (resultados agregados de src/modelo.py)
# ---------------------------------------------------------------------------
RESULTADOS = Path(__file__).resolve().parents[2] / "data" / "processed" / "modelo_resultados.json"
COLOR_MODELO = {"Clasificador de referencia": "#999999",
                "Regresión logística (L2)": "#0072B2", "SVM lineal": "#D55E00"}

with tab4:
    if not RESULTADOS.exists():
        st.warning("Aún no hay resultados del modelo. Ejecuta `python src/modelo.py`.")
        st.stop()
    res = json.loads(RESULTADOS.read_text(encoding="utf-8"))

    st.markdown(
        f"¿Hasta qué punto los volúmenes cerebrales permiten distinguir a una persona "
        f"**cognitivamente normal** (CDR 0, n = {res['n_controles']}) de una con **algún grado de "
        f"demencia** (CDR ≥ 0,5, n = {res['n_demencia']})? Se han entrenado dos modelos sencillos e "
        f"interpretables usando los volúmenes normalizados, la edad y el sexo. Las escalas MMSE y CDR "
        f"no se usan como entrada porque son precisamente las que definen los grupos."
    )

    filas = []
    for nombre, r in res["modelos"].items():
        mm, sd = r["metricas_media"], r["metricas_dt"]
        filas.append({"Modelo": nombre,
                      "Exactitud balanceada": f"{mm['exactitud_balanceada']:.2f} ± {sd['exactitud_balanceada']:.2f}",
                      "AUC-ROC": f"{mm['auc']:.2f} ± {sd['auc']:.2f}",
                      "Sensibilidad": f"{mm['sensibilidad']:.2f}",
                      "Especificidad": f"{mm['especificidad']:.2f}"})
    st.dataframe(pd.DataFrame(filas).set_index("Modelo"), width="stretch")
    st.caption("Media ± desviación típica en validación cruzada estratificada de 5 particiones "
               "(una sesión por participante).")

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for nombre, r in res["modelos"].items():
            fig.add_trace(go.Scatter(x=r["roc"]["fpr"], y=r["roc"]["tpr"], mode="lines", name=nombre,
                                     line=dict(color=COLOR_MODELO.get(nombre), width=3,
                                               dash="dot" if "referencia" in nombre else "solid")))
        fig.update_layout(title="Curva ROC media", height=420,
                          xaxis_title="Falsos positivos (1 − especificidad)",
                          yaxis_title="Verdaderos positivos (sensibilidad)",
                          legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, width="stretch")
    with c2:
        modelo_cm = st.selectbox("Matriz de confusión del modelo",
                                 [m for m in res["modelos"] if "referencia" not in m])
        cm = np.array(res["modelos"][modelo_cm]["matriz_confusion"])
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                        x=["Predicho: normal", "Predicho: demencia"],
                        y=["Real: normal", "Real: demencia"])
        fig.update_layout(height=380, coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")

    coef = pd.Series(res["coeficientes_regresion_logistica"]).sort_values(key=np.abs)
    fig = go.Figure(go.Bar(x=coef.values, y=coef.index, orientation="h",
                           marker_color=["#CC79A7" if v > 0 else "#0072B2" for v in coef.values]))
    fig.update_layout(title="Peso de cada variable en la regresión logística", height=420,
                      xaxis_title="Coeficiente (variables estandarizadas)")
    st.plotly_chart(fig, width="stretch")

    st.markdown(
        "**Cómo leer estos resultados:**\n"
        "- **Exactitud balanceada:** porcentaje medio de aciertos en cada grupo. Un 0,50 equivale a "
        "acertar por azar; un 1,00, a no fallar nunca.\n"
        "- **AUC-ROC:** capacidad del modelo para ordenar a las personas según su probabilidad de "
        "demencia. Cuanto más se acerca la curva a la esquina superior izquierda, mejor.\n"
        "- **Peso de cada variable:** las barras **rosas** indican que un valor mayor se asocia a más "
        "probabilidad de demencia; las **azules**, a menos. Cuanto más larga la barra, más influye.\n\n"
        "Estos resultados describen el comportamiento del modelo en el conjunto de participantes; "
        "**no sirven para diagnosticar a una persona concreta.**"
    )
