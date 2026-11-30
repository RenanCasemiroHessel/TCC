#!/bin/sh
# Refaz as predições e listas usadas pelas tabelas e, no fim, recalcula as tabelas (reproduzir_tabelas.sh).
# Precisa da base pública (preparar_dataset_estendido.py), dos caches (preparar_cache_singleview.py e
# preparar_cache_yolo.py) e dos pesos da release v1.0 descompactados na raiz. Leva cerca de 2 h na GPU.
# Os treinos em si estão em treinar_resnet18_yolo.sh, treinar_e1_e_controles.sh, treinar_resnet18_ref_e_effnet.sh e treinar_sementes_e_ablacao.sh.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
echo "=== Divisões por imagem e lista das 54 fotos idênticas";   $PY -u pipeline/exportar_divisoes.py
echo "=== MD5 e dHash (duplicatas entre e dentro dos lotes)";     $PY -u pipeline/verificar_duplicatas.py
echo "=== Ridge e XGBoost no cenário C (medidas do cache do YOLO)"; $PY -u pipeline/tabulares_cenario_c.py
echo "=== Cenários A, B', B e C no teste final (GPU)";           $PY -u pipeline/avaliar_cenarios_app.py
echo "=== YOLO11 nas fotos do desenvolvimento (GPU)";            $PY -u pipeline/yolo_vaca_desenvolvimento.py
for m in modelos/modelos_r18_yolo modelos/modelos_r1_ref_igual_yolo modelos/modelos_r3_efnet_igual_yolo; do
    echo "=== Caminho do aplicativo: $m";                          $PY -u pipeline/avaliar_uso_real.py --modelos "$m"
done
echo "=== Custo de cada rede (tempo e tamanho em disco)";        $PY -u pipeline/medir_custo.py
sh pipeline/reproduzir_tabelas.sh
