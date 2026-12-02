#!/bin/sh
# Recalcula os números, tabelas e figuras do texto só a partir das predições que estão no repositório.
# Não precisa da base de imagens nem dos pesos; roda em cerca de um minuto.
# Para refazer também as predições (precisa da base e dos pesos da release): sh pipeline/reproduzir_com_base.sh
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
echo "=== E1 (Tabela de E1, comparações com Holm e ablação)";  $PY -u pipeline/estatisticas_e1.py
echo "=== E2 e E3 (vistas, cenários A/B'/B/C, H2, controles, sementes)"; $PY -u pipeline/estatisticas_e2_e3.py
echo "=== Previsão constante, RMSE, resíduos e valores-p";       $PY -u pipeline/metricas_pendentes.py
echo "=== Calibração e viés por faixa (cenário C)";             $PY -u pipeline/calibracao_cenario_c.py
echo "=== Figuras dos cenários e da dispersão";                $PY -u pipeline/figuras_texto.py
echo "=== Fim. Saídas em resultados/"
