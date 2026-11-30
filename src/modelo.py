"""
Modelado exploratorio: clasificación de controles (CDR = 0) frente a CDR >= 0,5.

Entrada : data/processed/oasis_basal.parquet (una sesión por participante)
Salida  : data/processed/modelo_resultados.json  (solo resultados AGREGADOS)

Uso:  python src/modelo.py
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
DATOS = ROOT / "data" / "processed" / "oasis_basal.parquet"
SALIDA = ROOT / "data" / "processed" / "modelo_resultados.json"

SEMILLA = 42
N_PARTICIONES = 5

# Se excluyen la corteza y la sustancia blanca porque, junto con el volumen cerebral total
# (= sustancia gris + sustancia blanca), introducen una fuerte multicolinealidad que hace que
# los coeficientes no sean interpretables. Se conserva el volumen global y las estructuras regionales.
VOLUMENES = ["hipocampo", "entorrinal", "amigdala", "ventriculos_laterales", "cerebro_total"]
FEATURES = [f"{v}_pct_icv" for v in VOLUMENES] + ["edad_rm", "mujer"]

ETIQUETAS = {
    "hipocampo_pct_icv": "Hipocampo", "entorrinal_pct_icv": "Corteza entorrinal",
    "amigdala_pct_icv": "Amígdala", "ventriculos_laterales_pct_icv": "Ventrículos laterales",
    "corteza_pct_icv": "Corteza cerebral", "sustancia_blanca_pct_icv": "Sustancia blanca",
    "cerebro_total_pct_icv": "Volumen cerebral total", "edad_rm": "Edad", "mujer": "Sexo (mujer)",
}


def modelos():
    return {
        "Clasificador de referencia": DummyClassifier(strategy="most_frequent"),
        "Regresión logística (L2)": make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, max_iter=5000,
                                                 class_weight="balanced")),
        "SVM lineal": make_pipeline(
            StandardScaler(), SVC(kernel="linear", C=1.0, class_weight="balanced")),
    }


def puntuacion(modelo, X):
    """Puntuación continua para la curva ROC."""
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, 1]
    return modelo.decision_function(X)


def evaluar(nombre, plantilla, X, y, cv):
    metricas, y_true_all, y_pred_all = [], [], []
    fpr_grid = np.linspace(0, 1, 101)
    tprs = []
    for train, test in cv.split(X, y):
        m = clone(plantilla)
        m.fit(X.iloc[train], y.iloc[train])
        y_pred = m.predict(X.iloc[test])
        s = puntuacion(m, X.iloc[test])
        tn, fp, fn, tp = confusion_matrix(y.iloc[test], y_pred, labels=[0, 1]).ravel()
        auc = roc_auc_score(y.iloc[test], s) if len(np.unique(s)) > 1 else 0.5
        metricas.append({
            "exactitud_balanceada": balanced_accuracy_score(y.iloc[test], y_pred),
            "auc": auc,
            "sensibilidad": tp / (tp + fn) if (tp + fn) else np.nan,
            "especificidad": tn / (tn + fp) if (tn + fp) else np.nan,
        })
        fpr, tpr, _ = roc_curve(y.iloc[test], s)
        tprs.append(np.interp(fpr_grid, fpr, tpr))
        y_true_all.extend(y.iloc[test]); y_pred_all.extend(y_pred)

    met = pd.DataFrame(metricas)
    tpr_medio = np.mean(tprs, axis=0); tpr_medio[0] = 0.0
    cm = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1])
    return {
        "metricas_media": met.mean().round(3).to_dict(),
        "metricas_dt": met.std().round(3).to_dict(),
        "roc": {"fpr": fpr_grid.round(3).tolist(), "tpr": tpr_medio.round(3).tolist()},
        "matriz_confusion": cm.tolist(),
    }


def coeficientes(X, y):
    """Coeficientes de la regresión logística entrenada con todos los datos (variables estandarizadas)."""
    m = modelos()["Regresión logística (L2)"].fit(X, y)
    coef = m[-1].coef_[0]
    return (pd.Series(coef, index=[ETIQUETAS[c] for c in X.columns])
            .sort_values(key=np.abs, ascending=False).round(3).to_dict())


def correlaciones(X):
    """Muestra los pares de variables muy correlacionadas (|r| > 0,8)."""
    c = X.corr().abs()
    pares = [(a, b, c.loc[a, b]) for i, a in enumerate(c) for b in c.columns[i + 1:] if c.loc[a, b] > 0.8]
    print("Pares de variables con |r| > 0,8:", "ninguno" if not pares else "")
    for a, b, r in pares:
        print(f"  {ETIQUETAS[a]} – {ETIQUETAS[b]}: r = {r:.2f}")
    print()


def main():
    df = pd.read_parquet(DATOS)
    df["mujer"] = (df["sexo"] == "Mujer").astype(int)
    df = df.dropna(subset=FEATURES + ["demencia"])
    X, y = df[FEATURES], df["demencia"].astype(int)
    print(f"Participantes: {len(df)}  ·  controles: {(y == 0).sum()}  ·  CDR ≥ 0,5: {(y == 1).sum()}\n")

    correlaciones(X)
    cv = StratifiedKFold(n_splits=N_PARTICIONES, shuffle=True, random_state=SEMILLA)
    resultados = {"n": int(len(df)), "n_controles": int((y == 0).sum()),
                  "n_demencia": int((y == 1).sum()), "modelos": {}}
    for nombre, plantilla in modelos().items():
        r = evaluar(nombre, plantilla, X, y, cv)
        resultados["modelos"][nombre] = r
        mm, sd = r["metricas_media"], r["metricas_dt"]
        print(f"{nombre:<28} exactitud bal. = {mm['exactitud_balanceada']:.3f} ± {sd['exactitud_balanceada']:.3f}"
              f"   AUC = {mm['auc']:.3f} ± {sd['auc']:.3f}"
              f"   sens = {mm['sensibilidad']:.3f}   espec = {mm['especificidad']:.3f}")

    resultados["coeficientes_regresion_logistica"] = coeficientes(X, y)
    print("\nPeso de cada variable (regresión logística, variables estandarizadas):")
    for k, v in resultados["coeficientes_regresion_logistica"].items():
        print(f"  {k:<26} {v:+.3f}")

    SALIDA.write_text(json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nResultados guardados en {SALIDA}")


if __name__ == "__main__":
    main()
