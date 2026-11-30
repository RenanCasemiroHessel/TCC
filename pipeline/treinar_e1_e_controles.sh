#!/bin/sh
# (inclui R3 desde 12/11)
# R1 e R2, pedidos depois do feedback da orientadora (10/11/2026).
# R1: ResNet18 com máscara de referência, igual à ResNet18-YOLO em todo o resto
#     (mesmas 7.348 fotos, sem idênticas, 5 dobras, sem repetir pesados, marcador apagado, 4 medidas).
# R2: E1 sem as fotos idênticas (CNN, Ridge, XGBoost e MLP nas mesmas dobras).
# Cada etapa grava numa pasta nova; nada dos modelos atuais é sobrescrito.
# Se parar, rode de novo: o treino da CNN retoma do último checkpoint.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}  # troque por variável de ambiente, ex.: PY=.venv/bin/python sh ...
REF=dados/cache_singleview_256

echo "=== Início: $(date '+%d/%m %H:%M')"
$PY -u pipeline/filtrar_duplicatas.py

echo "=== R1. Treino: $(date '+%d/%m %H:%M')"
$PY -u pipeline/treinar_cnn_singleview_v2.py --backbone resnet18 --img-size 224 --batch 32 \
    --folds 5 --pesado-repeticoes 1 --modo-sticker nao \
    --cache-csv "$REF/dataset_igual_yolo.csv" \
    --cache-chaves "$REF/dataset_singleview_cache.csv" \
    --saida modelos/modelos_r1_ref_igual_yolo --avaliar-holdout
echo "=== R1. Caminho do aplicativo: $(date '+%d/%m %H:%M')"
$PY -u pipeline/avaliar_uso_real.py --modelos modelos/modelos_r1_ref_igual_yolo

echo "=== R2. CNN: $(date '+%d/%m %H:%M')"
$PY -u pipeline/treinar_cnn_singleview_v2.py --backbone resnet18 --img-size 224 --batch 32 \
    --folds 5 --modo-sticker so --holdout 0 \
    --cache-csv "$REF/dataset_sem_duplicatas.csv" \
    --saida modelos/modelos_e1_sem_duplicatas_cnn
echo "=== R2. Ridge e XGBoost: $(date '+%d/%m %H:%M')"
$PY -u pipeline/treinar_tabulares_v2.py --sticker \
    --cache-csv "$REF/dataset_sem_duplicatas.csv" \
    --saida modelos/modelos_e1_sem_duplicatas_tabulares
echo "=== R2. MLP: $(date '+%d/%m %H:%M')"
$PY -u pipeline/treinar_mlp_v2.py \
    --cache-csv "$REF/dataset_sem_duplicatas.csv" \
    --saida modelos/modelos_e1_sem_duplicatas_mlp

# R3: EfficientNetV2-S nas mesmas condições da ResNet18-YOLO (mesmo cache do YOLO, 224 px,
#     mesmas 7.348 fotos, 5 dobras, 4 medidas, sem repetir pesados). Só a arquitetura muda.
YOLO=dados/cache_singleview_yolo_256
echo "=== R3. Treino: $(date '+%d/%m %H:%M')"
$PY -u pipeline/treinar_cnn_singleview_v2.py --backbone efficientnet_v2_s --img-size 224 --batch 32 \
    --folds 5 --pesado-repeticoes 1 --modo-sticker nao \
    --cache-csv "$YOLO/dataset_singleview_cache.csv" \
    --cache-chaves "$REF/dataset_singleview_cache.csv" \
    --saida modelos/modelos_r3_efnet_igual_yolo --avaliar-holdout
echo "=== R3. Caminho do aplicativo: $(date '+%d/%m %H:%M')"
$PY -u pipeline/avaliar_uso_real.py --modelos modelos/modelos_r3_efnet_igual_yolo
echo "=== Fim: $(date '+%d/%m %H:%M')"
