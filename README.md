# Dashboard interactivo para la exploración de neuroimagen y análisis epidemiológico del Alzheimer

Trabajo Fin de Máster — Máster Universitario en Análisis y Visualización de Datos Masivos (UNIR).

Autor: Jacinto Javier Pérez Oller.

Herramienta web de analítica visual, desarrollada en Python y Streamlit, que integra datos de
neuroimagen estructural (OASIS-3) y datos epidemiológicos públicos (OMS / Our World in Data)
para profesionales sanitarios sin formación técnica en análisis de datos.

> **Uso exclusivamente exploratorio y divulgativo. No es una herramienta de diagnóstico.**

## Estructura

```
├── app/                 Aplicación Streamlit (página de inicio + módulos)
├── src/                 Pipeline de tratamiento de datos y modelado
├── data/
│   ├── raw/epi/         Datos epidemiológicos abiertos
│   ├── raw/oasis/       Datos OASIS-3 (NO incluidos en el repositorio)
│   └── processed/       Datos procesados
└── docs/                Figuras y documentación
```

## Datos

- **OASIS-3**: los datos no se incluyen en este repositorio porque su acuerdo de uso no permite
  redistribuirlos. Pueden solicitarse en https://sites.wustl.edu/oasisbrains/. Una vez concedido
  el acceso, descarga los ficheros de `OASIS3_data_files` desde NITRC-IR y colócalos en `data/raw/oasis/`.
- **Datos epidemiológicos**: Organización Mundial de la Salud (Global Health Estimates) a través de
  Our World in Data, con licencia abierta.

## Instalación y uso

```bash
pip install -r requirements.txt
python src/oasis_pipeline.py        # tratamiento de los datos de OASIS-3
```

## Agradecimientos

Data were provided by OASIS-3: Longitudinal Multimodal Neuroimaging. Principal Investigators:
T. Benzinger, D. Marcus, J. Morris; NIH P30 AG066444, P50 AG00561, P30 NS09857781, P01 AG026276,
P01 AG003991, R01 AG043434, UL1 TR000448, R01 EB009352.
