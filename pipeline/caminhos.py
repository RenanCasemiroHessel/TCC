"""Pastas do projeto, em um lugar só. Veja o mapa completo no README.md da raiz."""

import os

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DADOS = os.path.join(RAIZ, "dados")
MODELOS = os.path.join(RAIZ, "modelos")
RESULTADOS = os.path.join(RAIZ, "resultados")

# Base pública BMGF-LivestockWeight-CV, baixada por preparar_dataset_estendido.py (kagglehub).
# Pode ser trocada pela variável de ambiente BASE_BMGF.
BASE_BMGF = os.environ.get("BASE_BMGF", os.path.expanduser(
    "~/.cache/kagglehub/datasets/sadhliroomyprime/cattle-weight-detection-model-dataset-12k/versions/3/"
    "www.acmeai.tech Dataset - BMGF-LivestockWeight-CV/Pixel"))
