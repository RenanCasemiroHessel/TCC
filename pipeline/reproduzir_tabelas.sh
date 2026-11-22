#!/bin/sh
# Recalcula os números e tabelas do texto a partir das predições salvas (não treina nada, roda em minutos).
# Precisa da base pública (preparar_dataset_estendido.py) e dos caches (preparar_cache_singleview.py e
# preparar_cache_yolo.py) só para as duas primeiras etapas, que leem as imagens.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
echo "=== Divisões por imagem e lista das 54 fotos idênticas";  $PY -u pipeline/exportar_divisoes.py
echo "=== MD5 e dHash (duplicatas entre e dentro dos lotes)";    $PY -u pipeline/verificar_duplicatas.py
echo "=== E1 (Tabela XI e comparações com Holm)";               $PY -u pipeline/estatisticas_e1.py
echo "=== E2 e E3 (vistas, cenários A/B/C, H2, controles)";      $PY -u pipeline/estatisticas_e2_e3.py
echo "=== Previsão constante, RMSE, resíduos e valores-p";       $PY -u pipeline/metricas_pendentes.py
echo "=== Fim. Saídas em resultados/"
