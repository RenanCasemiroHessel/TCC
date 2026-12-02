#!/bin/sh
# Ponto de entrada único para os treinos e a reprodução das tabelas.
#
#   sh pipeline/rodar.sh                   roda tudo, na ordem abaixo
#   sh pipeline/rodar.sh <etapa> [...]     roda só as etapas pedidas, na ordem em que forem dadas
#   sh pipeline/rodar.sh --lista           mostra as etapas
#
# A etapa é o nome do script em pipeline/, com ou sem o prefixo e o .sh:
#   sh pipeline/rodar.sh resnet18_yolo
#   sh pipeline/rodar.sh treinar_resnet18_yolo.sh
#   sh pipeline/rodar.sh tabelas
# Cada script também roda sozinho (sh pipeline/<script>.sh). O interpretador vem da variável PY
# (padrão: python), por exemplo: PY=.venv/bin/python sh pipeline/rodar.sh tabelas
set -e
cd "$(dirname "$0")/.."
export PY="${PY:-python}"

# Ordem de "tudo": cada etapa usa o que as anteriores gravam.
ETAPAS="treinar_resnet18_yolo treinar_e1_e_controles treinar_resnet18_ref_e_effnet treinar_sementes_e_ablacao reproduzir_com_base reproduzir_tabelas"

descricao() {
    case "$1" in
        treinar_resnet18_yolo)          echo "ResNet18-YOLO do protótipo (cria o cache do YOLO11) e MLP do E1" ;;
        treinar_e1_e_controles)         echo "E1 sem fotos idênticas e controles de máscara e de arquitetura" ;;
        treinar_resnet18_ref_e_effnet)  echo "ResNet18-Ref e EffNetV2-384 sem fotos idênticas e cenários A, B e C" ;;
        treinar_sementes_e_ablacao)     echo "Ablação do E1, sementes 1 a 4, Ref de 5 dobras, cenário B' e YOLO no desenvolvimento" ;;
        reproduzir_com_base)            echo "Divisões, duplicatas, Ridge/XGBoost no cenário C, cenários e custo (precisa da base); ~2 h" ;;
        reproduzir_tabelas)             echo "Tabelas, estatísticas, calibração e figuras a partir das predições (não precisa da base); ~1 min" ;;
    esac
}

resolver() {
    n=$(basename "$1" .sh)
    for c in "$n" "treinar_$n" "reproduzir_$n"; do
        [ -f "pipeline/$c.sh" ] && { echo "$c"; return 0; }
    done
    return 1
}

if [ "$1" = "--lista" ] || [ "$1" = "-l" ]; then
    echo "Etapas (sem argumento, todas rodam nesta ordem):"
    for e in $ETAPAS; do printf '  %-32s %s\n' "$e" "$(descricao "$e")"; done
    exit 0
fi

# Confere todos os nomes antes de começar, para não parar no meio por um erro de digitação.
if [ $# -eq 0 ]; then
    PEDIDAS=$ETAPAS
else
    PEDIDAS=""
    for a in "$@"; do
        e=$(resolver "$a") || { echo "Etapa desconhecida: $a (veja: sh pipeline/rodar.sh --lista)" >&2; exit 1; }
        PEDIDAS="$PEDIDAS $e"
    done
fi

for e in $PEDIDAS; do
    echo "########## $e: $(date '+%d/%m %H:%M')"
    sh "pipeline/$e.sh"
done
echo "########## Fim: $(date '+%d/%m %H:%M')"
