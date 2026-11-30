#!/bin/sh
# Rodadas pedidas no parecer da orientação (27/11/2026). Nada dos modelos atuais é sobrescrito.
#   1. Cenário B' (máscara de referência, sem medidas, marcador apagado) e lista única do teste final  [1.2, 3.1]
#   2. YOLO11 só com cow e com as 5 classes nas 6.304 fotos do desenvolvimento                          [2.5]
#   3. Ablação do E1: CNN sem as medidas e a mesma cabeça só com as medidas                              [2.3]
#   4. Sementes de treino 1 a 4 da ResNet18-YOLO (a semente 42 é a do texto)                             [2.1]
#   5. ResNet18-Ref com 5 dobras, sementes 42 e 1 a 4                                                    [2.6]
#   6. Sementes 1 a 4 dos controles de máscara e de arquitetura                                           [2.1]
# As dobras, a validação interna e o teste final não mudam com a semente (ver --seed-treino).
# Se parar, rode de novo: cada treino retoma do último checkpoint e as etapas já concluídas pulam.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}  # troque por variável de ambiente, ex.: PY=.venv/bin/python sh ...
REF=dados/cache_singleview_256
YOLO=dados/cache_singleview_yolo_256
SEM=modelos/sementes
SEMENTES=${SEMENTES:-"1 2 3 4"}
mkdir -p "$SEM"

feito() { [ -f "$1/resultados.json" ] && [ -f "$1/uso_real.csv" ]; }

echo "=== Início: $(date '+%d/%m %H:%M')"
for modo in sem-medidas sem-imagem; do
    SAIDA=modelos/modelos_e1_ablacao_$modo
    [ -f "$SAIDA/resultados.json" ] && continue
    echo "=== 3. Ablação E1 $modo: $(date '+%d/%m %H:%M')"
    $PY -u pipeline/treinar_cnn_singleview_v2.py --backbone resnet18 --img-size 224 --batch 32 \
        --folds 5 --modo-sticker so --holdout 0 --$modo \
        --cache-csv "$REF/dataset_sem_duplicatas.csv" --saida "$SAIDA"
done

for s in $SEMENTES; do
    SAIDA=$SEM/r18_yolo_s$s
    feito "$SAIDA" && continue
    echo "=== 4. ResNet18-YOLO semente $s: $(date '+%d/%m %H:%M')"
    $PY -u pipeline/treinar_cnn_singleview_v2.py --backbone resnet18 --img-size 224 --batch 32 \
        --folds 5 --pesado-repeticoes 1 --modo-sticker nao --seed-treino "$s" \
        --cache-csv "$YOLO/dataset_singleview_cache.csv" \
        --cache-chaves "$REF/dataset_singleview_cache.csv" \
        --saida "$SAIDA" --avaliar-holdout
    $PY -u pipeline/avaliar_uso_real.py --modelos "$SAIDA"
done

for s in 42 $SEMENTES; do
    SAIDA=$SEM/r18_ref_5dobras_s$s
    feito "$SAIDA" && continue
    echo "=== 5. ResNet18-Ref 5 dobras semente $s: $(date '+%d/%m %H:%M')"
    $PY -u pipeline/treinar_cnn_singleview_v2.py --backbone resnet18 --img-size 224 --batch 32 \
        --folds 5 --pesado-repeticoes 10 --modo-sticker todos --seed-treino "$s" \
        --cache-csv "$REF/dataset_sem_duplicatas.csv" \
        --cache-chaves "$REF/dataset_singleview_cache.csv" \
        --saida "$SAIDA" --avaliar-holdout
    $PY -u pipeline/avaliar_uso_real.py --modelos "$SAIDA"
done

for s in $SEMENTES; do
    SAIDA=$SEM/ctrl_mascara_s$s
    feito "$SAIDA" && continue
    echo "=== 6a. Controle de máscara semente $s: $(date '+%d/%m %H:%M')"
    $PY -u pipeline/treinar_cnn_singleview_v2.py --backbone resnet18 --img-size 224 --batch 32 \
        --folds 5 --pesado-repeticoes 1 --modo-sticker nao --seed-treino "$s" \
        --cache-csv "$REF/dataset_igual_yolo.csv" \
        --cache-chaves "$REF/dataset_singleview_cache.csv" \
        --saida "$SAIDA" --avaliar-holdout
    $PY -u pipeline/avaliar_uso_real.py --modelos "$SAIDA"
done

for s in $SEMENTES; do
    SAIDA=$SEM/ctrl_arq_s$s
    feito "$SAIDA" && continue
    echo "=== 6b. Controle de arquitetura semente $s: $(date '+%d/%m %H:%M')"
    $PY -u pipeline/treinar_cnn_singleview_v2.py --backbone efficientnet_v2_s --img-size 224 --batch 32 \
        --folds 5 --pesado-repeticoes 1 --modo-sticker nao --seed-treino "$s" \
        --cache-csv "$YOLO/dataset_singleview_cache.csv" \
        --cache-chaves "$REF/dataset_singleview_cache.csv" \
        --saida "$SAIDA" --avaliar-holdout
    $PY -u pipeline/avaliar_uso_real.py --modelos "$SAIDA"
done
# por último: só inferência, limitadas pela CPU (a GPU fica quase parada)
if ! $PY -c "import pandas as pd,sys; sys.exit(0 if 'r18_manual_apagado' in pd.read_csv('resultados/caminho_app/teste_final_caminho_real_sem_dup.csv').columns else 1)"; then
    echo "=== 1. Cenários A, B' e B, C: $(date '+%d/%m %H:%M')"
    $PY -u pipeline/avaliar_cenarios_app.py
fi
if [ ! -f resultados/caminho_app/yolo_desenvolvimento.csv ]; then
    echo "=== 2. YOLO no desenvolvimento: $(date '+%d/%m %H:%M')"
    $PY -u pipeline/yolo_vaca_desenvolvimento.py
fi

echo "=== Fim: $(date '+%d/%m %H:%M')"
