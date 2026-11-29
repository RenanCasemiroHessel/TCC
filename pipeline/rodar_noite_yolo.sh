#!/bin/sh
# Treinos noturnos.
# B: MLP com PCA nas 5 dobras do E1 (CPU, minutos). Se falhar, o resto continua.
# A: ResNet18 como o app funciona (máscara do YOLO, sem marcador): cache, treino de 5 dobras e avaliação.
# Se parar, rode de novo: cada etapa retoma de onde estava.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}  # troque por variável de ambiente, ex.: PY=.venv/bin/python sh ...
CACHE=dados/cache_singleview_yolo_256
SAIDA=modelos/modelos_r18_yolo

echo "=== Início: $(date '+%d/%m %H:%M')"
echo "=== B. MLP: $(date '+%d/%m %H:%M')"
$PY -u pipeline/treinar_mlp_v2.py || echo "!!! MLP falhou; seguindo com o treino A"
echo "=== A. Cache do YOLO: $(date '+%d/%m %H:%M')"
$PY -u pipeline/preparar_cache_yolo.py --saida "$CACHE"
echo "=== Treino: $(date '+%d/%m %H:%M')"
$PY -u pipeline/treinar_cnn_singleview_v2.py --backbone resnet18 --img-size 224 --batch 32 \
    --folds 5 --pesado-repeticoes 1 --modo-sticker nao \
    --cache-csv "$CACHE/dataset_singleview_cache.csv" \
    --cache-chaves dados/cache_singleview_256/dataset_singleview_cache.csv \
    --saida "$SAIDA" --avaliar-holdout
echo "=== Avaliação: $(date '+%d/%m %H:%M')"
$PY -u pipeline/avaliar_uso_real.py --modelos "$SAIDA"
echo "=== Fim: $(date '+%d/%m %H:%M')"
