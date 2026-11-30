"""
Pipeline de tratamiento de los datos de OASIS-3.

Entrada  : CSV descargados de NITRC-IR (OASIS3_data_files) en data/raw/oasis/
Salida   : data/processed/
    - oasis_sesiones.parquet     (todas las sesiones emparejadas; datos individuales, SOLO LOCAL)
    - oasis_basal.parquet        (una sesión por participante;   datos individuales, SOLO LOCAL)
    - oasis_resumen_grupos.csv   (estadísticos agregados por grupo CDR; se puede compartir)
    - oasis_flujo_filtros.csv    (nº de registros tras cada filtro; se puede compartir)

Uso:  python src/oasis_pipeline.py
"""
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "oasis"
OUT = ROOT / "data" / "processed"

MAX_DIAS_EMPAREJAMIENTO = 365  # distancia máxima entre RM y visita clínica


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def buscar_csv(nombre: str) -> Path:
    """Localiza un CSV de OASIS en cualquier subcarpeta de data/raw/oasis."""
    encontrados = list(RAW.rglob(nombre))
    if not encontrados:
        sys.exit(f"[ERROR] No se encuentra {nombre} dentro de {RAW}")
    return encontrados[0]


def dias_desde_etiqueta(etiqueta: str) -> float:
    """Extrae los días desde la entrada en el estudio de etiquetas tipo 'OAS30001_MR_d0129'."""
    m = re.search(r"_d(\d+)", str(etiqueta))
    return float(m.group(1)) if m else np.nan


flujo = []


def registrar(paso: str, df: pd.DataFrame, col_sujeto: str = "OASISID"):
    n_reg = len(df)
    n_suj = df[col_sujeto].nunique() if col_sujeto in df else np.nan
    flujo.append({"paso": paso, "registros": n_reg, "participantes": n_suj})
    print(f"  {paso:<55} registros={n_reg:>6}  participantes={n_suj}")


# ---------------------------------------------------------------------------
# 1. Carga
# ---------------------------------------------------------------------------
def cargar():
    fs = pd.read_csv(buscar_csv("OASIS3_Freesurfer_output.csv"), low_memory=False)
    cdr = pd.read_csv(buscar_csv("OASIS3_UDSb4_cdr.csv"), low_memory=False)
    demo = pd.read_csv(buscar_csv("OASIS3_demographics.csv"), low_memory=False)
    return fs, cdr, demo


# ---------------------------------------------------------------------------
# 2. FreeSurfer: control de calidad, una segmentación por sesión
# ---------------------------------------------------------------------------
def preparar_freesurfer(fs: pd.DataFrame) -> pd.DataFrame:
    fs = fs.rename(columns={"Subject": "OASISID"})
    registrar("FreeSurfer: segmentaciones descargadas", fs)

    print("\n  Valores de 'FS QC Status' (recuento):")
    print(fs["FS QC Status"].value_counts(dropna=False).to_string(), "\n")
    qc = fs["FS QC Status"].astype(str).str.lower()
    fs = fs[qc.str.contains("pass") | qc.str.contains("usable")]
    registrar("FreeSurfer: superan el control de calidad", fs)

    fs["dias_mr"] = fs["MR_session"].map(dias_desde_etiqueta)
    fs = fs.dropna(subset=["dias_mr", "IntraCranialVol"])
    # si una sesión tiene varias versiones de FreeSurfer, nos quedamos con la última
    fs = fs.sort_values(["MR_session", "version"]).drop_duplicates("MR_session", keep="last")
    registrar("FreeSurfer: una segmentación por sesión de RM", fs)
    return fs


# ---------------------------------------------------------------------------
# 3. Variables derivadas: volúmenes normalizados por el volumen intracraneal
# ---------------------------------------------------------------------------
VOLUMENES = {
    "hipocampo": ["TOTAL_HIPPOCAMPUS_VOLUME"],
    "amigdala": ["Left-Amygdala_volume", "Right-Amygdala_volume"],
    "entorrinal": ["lh_entorhinal_volume", "rh_entorhinal_volume"],
    "ventriculos_laterales": ["Left-Lateral-Ventricle_volume", "Right-Lateral-Ventricle_volume",
                              "Left-Inf-Lat-Vent_volume", "Right-Inf-Lat-Vent_volume"],
    "corteza": ["CortexVol"],
    "sustancia_gris_total": ["TotalGrayVol"],
    "sustancia_blanca": ["CorticalWhiteMatterVol"],
    "cerebro_total": ["TotalGrayVol", "CorticalWhiteMatterVol"],
}


def derivar_volumenes(df: pd.DataFrame) -> pd.DataFrame:
    df["icv_ml"] = df["IntraCranialVol"] / 1000
    for nombre, cols in VOLUMENES.items():
        bruto = df[cols].sum(axis=1, min_count=len(cols))
        df[f"{nombre}_ml"] = bruto / 1000
        df[f"{nombre}_pct_icv"] = 100 * bruto / df["IntraCranialVol"]
    return df


# ---------------------------------------------------------------------------
# 4. Emparejamiento RM <-> visita clínica más cercana (CDR y MMSE)
# ---------------------------------------------------------------------------
def emparejar(fs: pd.DataFrame, cdr: pd.DataFrame) -> pd.DataFrame:
    cdr = cdr.rename(columns={"days_to_visit": "dias_visita"})
    cdr["dias_visita"] = pd.to_numeric(cdr["dias_visita"], errors="coerce").astype(float)
    cdr["CDRTOT"] = pd.to_numeric(cdr["CDRTOT"], errors="coerce")
    cdr = cdr.dropna(subset=["CDRTOT", "dias_visita"])
    cdr = cdr[["OASISID", "dias_visita", "CDRTOT", "CDRSUM", "MMSE", "dx1"]]

    fs["dias_mr"] = fs["dias_mr"].astype(float)
    fs = fs.sort_values("dias_mr")
    cdr = cdr.sort_values("dias_visita")
    df = pd.merge_asof(
        fs, cdr,
        left_on="dias_mr", right_on="dias_visita", by="OASISID",
        direction="nearest", tolerance=MAX_DIAS_EMPAREJAMIENTO,
    )
    df = df.dropna(subset=["CDRTOT"])
    df["dias_entre_rm_y_visita"] = (df["dias_mr"] - df["dias_visita"]).abs()
    registrar(f"Sesiones con evaluación CDR a ≤ {MAX_DIAS_EMPAREJAMIENTO} días", df)
    return df


# ---------------------------------------------------------------------------
# 5. Demografía y grupos diagnósticos
# ---------------------------------------------------------------------------
GRUPOS = {0.0: "Cognitivamente normal", 0.5: "Demencia muy leve", 1.0: "Demencia leve o superior"}
ORDEN_GRUPOS = list(GRUPOS.values())


def anadir_demografia(df: pd.DataFrame, demo: pd.DataFrame) -> pd.DataFrame:
    print("\n  Códigos de 'GENDER' en demografía (recuento):")
    print(demo["GENDER"].value_counts(dropna=False).to_string(), "\n")
    demo = demo[["OASISID", "AgeatEntry", "GENDER", "EDUC", "APOE"]]
    df = df.merge(demo, on="OASISID", how="left")
    df["edad_rm"] = df["AgeatEntry"] + df["dias_mr"] / 365.25
    # Diccionario de datos OASIS-3: GENDER 1 = hombre, 2 = mujer (VERIFICAR con el recuento impreso)
    df["sexo"] = df["GENDER"].map({1: "Hombre", 2: "Mujer"})
    df["grupo_cdr"] = pd.cut(df["CDRTOT"], bins=[-0.1, 0.25, 0.75, 10],
                             labels=ORDEN_GRUPOS)
    df["demencia"] = (df["CDRTOT"] >= 0.5).astype(int)
    df = df.dropna(subset=["edad_rm", "grupo_cdr"])
    registrar("Sesiones con edad y grupo CDR válidos", df)
    return df


# ---------------------------------------------------------------------------
# 6. Control de calidad de volúmenes y selección de sesión basal
# ---------------------------------------------------------------------------
def control_calidad(df: pd.DataFrame) -> pd.DataFrame:
    vars_clave = [f"{v}_pct_icv" for v in VOLUMENES]
    df = df.dropna(subset=vars_clave)
    registrar("Sesiones sin valores ausentes en los volúmenes", df)
    # valores extremos: fuera de ±4 desviaciones típicas se consideran error de segmentación
    z = (df[vars_clave] - df[vars_clave].mean()) / df[vars_clave].std()
    df = df[(z.abs() <= 4).all(axis=1)]
    registrar("Sesiones sin valores extremos (|z| ≤ 4)", df)
    return df


def sesion_basal(df: pd.DataFrame) -> pd.DataFrame:
    basal = df.sort_values("dias_mr").drop_duplicates("OASISID", keep="first")
    registrar("Conjunto basal: primera sesión válida de cada participante", basal)
    return basal


# ---------------------------------------------------------------------------
# 7. Resumen agregado por grupo (tabla para la memoria)
# ---------------------------------------------------------------------------
def resumen_grupos(basal: pd.DataFrame) -> pd.DataFrame:
    g = basal.groupby("grupo_cdr", observed=True)
    res = pd.DataFrame({
        "n": g.size(),
        "edad_media": g["edad_rm"].mean().round(1),
        "edad_dt": g["edad_rm"].std().round(1),
        "pct_mujeres": (g["sexo"].apply(lambda s: (s == "Mujer").mean() * 100)).round(1),
        "educacion_media": g["EDUC"].mean().round(1),
        "mmse_medio": g["MMSE"].mean().round(1),
        "mmse_dt": g["MMSE"].std().round(1),
        "hipocampo_pct_icv_medio": g["hipocampo_pct_icv"].mean().round(3),
        "cerebro_total_pct_icv_medio": g["cerebro_total_pct_icv"].mean().round(2),
    })
    tot = basal.agg({"edad_rm": ["mean", "std"]})
    res.loc["Total", "n"] = len(basal)
    res.loc["Total", "edad_media"] = round(tot.loc["mean", "edad_rm"], 1)
    res.loc["Total", "edad_dt"] = round(tot.loc["std", "edad_rm"], 1)
    res.loc["Total", "pct_mujeres"] = round((basal["sexo"] == "Mujer").mean() * 100, 1)
    res.loc["Total", "educacion_media"] = round(basal["EDUC"].mean(), 1)
    res.loc["Total", "mmse_medio"] = round(basal["MMSE"].mean(), 1)
    res.loc["Total", "mmse_dt"] = round(basal["MMSE"].std(), 1)
    res["n"] = res["n"].astype(int)
    return res


# ---------------------------------------------------------------------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("== Pipeline OASIS-3 ==\n")
    fs, cdr, demo = cargar()
    print(f"  Ficheros cargados: FreeSurfer={len(fs)}, CDR={len(cdr)}, demografía={len(demo)}\n")

    fs = preparar_freesurfer(fs)
    fs = derivar_volumenes(fs)
    df = emparejar(fs, cdr)
    df = anadir_demografia(df, demo)
    df = control_calidad(df)
    basal = sesion_basal(df)

    columnas = (["OASISID", "MR_session", "dias_mr", "dias_entre_rm_y_visita", "edad_rm", "sexo",
                 "EDUC", "APOE", "CDRTOT", "CDRSUM", "MMSE", "dx1", "grupo_cdr", "demencia", "icv_ml"]
                + [f"{v}_ml" for v in VOLUMENES] + [f"{v}_pct_icv" for v in VOLUMENES])
    df[columnas].to_parquet(OUT / "oasis_sesiones.parquet", index=False)
    basal[columnas].to_parquet(OUT / "oasis_basal.parquet", index=False)

    res = resumen_grupos(basal)
    res.to_csv(OUT / "oasis_resumen_grupos.csv")
    pd.DataFrame(flujo).to_csv(OUT / "oasis_flujo_filtros.csv", index=False)

    print("\n== Resumen por grupo (conjunto basal) ==")
    print(res.to_string())
    print("\n== Distribución de CDR en el conjunto basal ==")
    print(basal["CDRTOT"].value_counts().sort_index().to_string())
    print(f"\nFicheros guardados en {OUT}")


if __name__ == "__main__":
    main()
