"""Gera versões do cache de referência sem as fotos idênticas.

As fotos idênticas (mesmo MD5) já foram removidas na montagem do cache do YOLO
(preparar_cache_yolo.py). Aqui elas são identificadas como as fotos que estão no
cache de referência e não estão no do YOLO, descontadas as que o YOLO não detectou.

Saídas, em dados/cache_singleview_256/:
  dataset_sem_duplicatas.csv  todas as fotos menos as idênticas (E1 sem duplicatas)
  dataset_igual_yolo.csv      exatamente as fotos da ResNet18-YOLO (R1)
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caminhos import DADOS  # noqa: E402

REF = os.path.join(DADOS, "cache_singleview_256")
YOLO = os.path.join(DADOS, "cache_singleview_yolo_256")


def ident(df):
    return df["key"] + "|" + df["vista"]


def main():
    ref = pd.read_csv(os.path.join(REF, "dataset_singleview_cache.csv"))
    yolo = pd.read_csv(os.path.join(YOLO, "dataset_singleview_cache.csv"))
    sem_det = pd.read_csv(os.path.join(YOLO, "sem_deteccao.csv"))

    fora = ~ident(ref).isin(ident(yolo))
    duplicatas = fora & ~ident(ref).isin(ident(sem_det))
    n = int(duplicatas.sum())
    if n != 54:
        sys.exit(f"  ERRO: esperava 54 fotos idênticas, achei {n}. Confira os caches.")

    sem_dup = ref[~duplicatas].reset_index(drop=True)
    igual_yolo = ref[~fora].reset_index(drop=True)
    sem_dup.to_csv(os.path.join(REF, "dataset_sem_duplicatas.csv"), index=False)
    igual_yolo.to_csv(os.path.join(REF, "dataset_igual_yolo.csv"), index=False)
    print(f"  Fotos idênticas removidas: {n}")
    print(f"  dataset_sem_duplicatas.csv: {len(sem_dup)} fotos "
          f"({sem_dup['log_sticker_ratio'].notna().sum()} com marcador visível)")
    print(f"  dataset_igual_yolo.csv: {len(igual_yolo)} fotos")

    # mesmo filtro no cache de 448 px, usado pela EfficientNetV2-S de 384 px
    c448 = os.path.join(DADOS, "cache_singleview_448")
    ref448 = pd.read_csv(os.path.join(c448, "dataset_singleview_cache.csv"))
    fora448 = ident(ref448).isin(set(ident(ref[duplicatas])))
    if int(fora448.sum()) != n:
        sys.exit(f"  ERRO: o cache de 448 px tem {int(fora448.sum())} das {n} fotos idênticas.")
    ref448[~fora448].reset_index(drop=True).to_csv(os.path.join(c448, "dataset_sem_duplicatas.csv"), index=False)
    print(f"  cache 448 px sem duplicatas: {int((~fora448).sum())} fotos")


if __name__ == "__main__":
    main()
