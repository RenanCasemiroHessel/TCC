#!/bin/sh
# R4 (12/11/2026): os dois modelos de E2 e E3 treinados de novo sem as fotos idênticas,
# com a mesma configuração de antes e os mesmos animais no teste final.
#   ResNet18, 3 dobras, máscara de referência, medidas do marcador quando houver, pesados 10x
#   EfficientNetV2-S, 384 px, 5 dobras, medidas do marcador quando houver, pesados 1x
# Depois, o caminho do aplicativo é reavaliado com os dois modelos novos.
# Cada etapa grava numa pasta nova; nada dos modelos atuais é sobrescrito.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}  # troque por variável de ambiente, ex.: PY=.venv/bin/python sh ...
REF=dados/cache_singleview_256
C448=dados/cache_singleview_448

echo "=== Início: $(date '+%d/%m %H:%M')"
$PY -u pipeline/filtrar_duplicatas.py

echo "=== R4a. ResNet18 sem duplicatas: $(date '+%d/%m %H:%M')"
$PY -u pipeline/treinar_cnn_singleview_v2.py --backbone resnet18 --img-size 224 --batch 32 \
    --folds 3 --pesado-repeticoes 10 --modo-sticker todos \
    --cache-csv "$REF/dataset_sem_duplicatas.csv" \
    --cache-chaves "$REF/dataset_singleview_cache.csv" \
    --saida modelos/modelos_r18_ref_sem_dup --avaliar-holdout

echo "=== R4b. EfficientNetV2-S 384 px sem duplicatas: $(date '+%d/%m %H:%M')"
$PY -u pipeline/treinar_cnn_singleview_v2.py --backbone efficientnet_v2_s --img-size 384 --batch 16 \
    --folds 5 --pesado-repeticoes 1 --modo-sticker todos \
    --cache-csv "$C448/dataset_sem_duplicatas.csv" \
    --cache-chaves "$C448/dataset_singleview_cache.csv" \
    --saida modelos/modelos_ef384_sem_dup --avaliar-holdout

echo "=== R4c. Caminho do aplicativo: $(date '+%d/%m %H:%M')"
$PY -u pipeline/avaliar_cenarios_app.py
echo "=== Fim: $(date '+%d/%m %H:%M')"
