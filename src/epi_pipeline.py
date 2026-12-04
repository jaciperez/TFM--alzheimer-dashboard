"""
Pipeline de datos epidemiológicos: mortalidad por enfermedad de Alzheimer y otras demencias.

Fuente : Organización Mundial de la Salud, Global Health Estimates, a través de Our World in Data
Salida : data/raw/epi/<indicador>.csv / .json   (datos y metadatos originales)
         data/processed/epi.parquet             (formato largo: entidad, codigo, anio, indicador, valor)
         data/processed/epi_meta.json           (título, unidad y fuente de cada indicador)

Uso:  python src/epi_pipeline.py
"""
from pathlib import Path
import json
import sys

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "epi"
OUT = ROOT / "data" / "processed"

BASE = "https://ourworldindata.org/grapher/{slug}.{ext}?v=1&csvType=full&useColumnShortNames=false"
CABECERAS = {"User-Agent": "Mozilla/5.0 (compatible; TFM-alzheimer-dashboard)"}

# Indicadores (gráficos de Our World in Data basados en datos de la OMS, descargables)
INDICADORES = {
    "tasa_mortalidad": "death-rate-from-alzheimers-other-dementias-ghe",
    "muertes": "deaths-from-alzheimers-other-dementias",
}


def descargar(slug: str) -> tuple[Path, Path]:
    RAW.mkdir(parents=True, exist_ok=True)
    rutas = []
    for ext in ("csv", "metadata.json"):
        destino = RAW / f"{slug}.{'csv' if ext == 'csv' else 'json'}"
        r = requests.get(BASE.format(slug=slug, ext=ext), headers=CABECERAS, timeout=60)
        r.raise_for_status()
        destino.write_bytes(r.content)
        rutas.append(destino)
    return rutas[0], rutas[1]


def leer_metadatos(ruta: Path, slug: str) -> dict:
    meta = json.loads(ruta.read_text(encoding="utf-8"))
    chart = meta.get("chart", {})
    col = next(iter(meta.get("columns", {}).values()), {})
    return {
        "slug": slug,
        "titulo": chart.get("title") or col.get("titleLong") or slug,
        "subtitulo": chart.get("subtitle") or col.get("descriptionShort", ""),
        "unidad": col.get("unit", ""),
        "fuente": col.get("citationShort") or chart.get("citation", ""),
        "periodo": col.get("timespan", ""),
    }


def procesar(ruta_csv: Path, indicador: str) -> pd.DataFrame:
    df = pd.read_csv(ruta_csv)
    col_valor = [c for c in df.columns if c not in ("Entity", "Code", "Year")][-1]
    df = df.rename(columns={"Entity": "entidad", "Code": "codigo", "Year": "anio", col_valor: "valor"})
    df = df[["entidad", "codigo", "anio", "valor"]].dropna(subset=["valor"])
    # Tipo de entidad: país (código ISO de 3 letras), mundo o agregado regional
    es_pais = df["codigo"].fillna("").str.fullmatch(r"[A-Z]{3}")
    df["tipo"] = "Región"
    df.loc[es_pais, "tipo"] = "País"
    df.loc[df["entidad"] == "World", "tipo"] = "Mundo"
    df["indicador"] = indicador
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tablas, metas = [], {}
    for indicador, slug in INDICADORES.items():
        print(f"Descargando {slug} ...")
        try:
            ruta_csv, ruta_meta = descargar(slug)
        except requests.RequestException as e:
            print(f"  [AVISO] No se pudo descargar ({e}). Se omite este indicador.")
            continue
        metas[indicador] = leer_metadatos(ruta_meta, slug)
        t = procesar(ruta_csv, indicador)
        tablas.append(t)
        print(f"  {metas[indicador]['titulo']} · {metas[indicador]['unidad']}")
        print(f"  {t['entidad'].nunique()} entidades ({(t.groupby('tipo')['entidad'].nunique()).to_dict()}), "
              f"años {t['anio'].min()}–{t['anio'].max()}")

    if not tablas:
        sys.exit("[ERROR] No se ha podido descargar ningún indicador.")
    pd.concat(tablas).to_parquet(OUT / "epi.parquet", index=False)
    (OUT / "epi_meta.json").write_text(json.dumps(metas, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDatos guardados en {OUT}")


if __name__ == "__main__":
    main()
