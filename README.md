# Estimativa não invasiva do peso de bovinos por fotografia

**Trabalho de Conclusão de Curso — Centro Universitário FEI, 2º semestre/2026**

Autores: Gustavo Mendes Franco Lapin Atui · Rafael Takahagi Mendes · Renan Casemiro Hessel
Orientadora: Profa. Dra. Gabriela Oliveira Biondi

---

## Resumo

O pipeline estima o peso de um bovino a partir de uma única foto, lateral ou traseira. O YOLO11n-seg separa o animal do fundo, e uma ResNet18 estima o peso a partir do recorte, de medidas da máscara e do sexo informado.

No teste final da base pública, com animais fora do treino:

- **condições do protótipo** (máscara do YOLO11, sem medidas do marcador de escala): conjunto de cinco ResNet18-YOLO com **MAE de 24,19 kg** (MAPE 15,5%) nas 1.103 fotos com detecção;
- **máscara de referência e medidas do marcador**: conjunto de três ResNet18 com MAE de 22,27 kg nas 1.107 fotos.

Os erros passam de 37 kg abaixo de 100 kg e acima de 200 kg. Os resultados valem para a base pública (gado de Bangladesh, de 36 a 420 kg); não houve validação em campo, com Nelore nem com pesagens sucessivas, e o sistema não substitui a balança.

---

## Base de dados

- **Fonte:** [BMGF-LivestockWeight-CV](https://www.kaggle.com/datasets/sadhliroomyprime/cattle-weight-detection-model-dataset-12k), baixada com `kagglehub`, lotes B2, B3 e B4.
- **Base usada:** 7.465 fotos de 5.023 animais, de 36 a 420 kg. Todos os animais têm foto lateral; 2.442 têm também a traseira. As 6 fotos acima de 420 kg ficam fora de todos os treinos e servem só para testar a extrapolação.
- **Fotos idênticas:** 27 grupos de arquivos com o mesmo MD5 (54 fotos, 26 grupos com pesos diferentes) foram retirados de todos os treinos. A lista está em [`resultados/divisoes/fotos_identicas_removidas.csv`](resultados/divisoes/fotos_identicas_removidas.csv); a verificação por MD5 e dHash (com a rotação EXIF aplicada), em `pipeline/verificar_duplicatas.py`.
- **Divisões:** 15% dos animais (semente 123) formam o teste final; o restante é dividido em dobras agrupadas por animal. O conjunto e a dobra de cada foto em cada modelo estão em [`resultados/divisoes/divisoes_por_imagem.csv`](resultados/divisoes/divisoes_por_imagem.csv).

---

## Resultados

### E1: CNN e linhas de base

Validação cruzada de 5 dobras agrupadas por animal, mesmas divisões em todos os modelos, 4.970 fotos laterais com marcador visível.

| Modelo | MAE (kg) | RMSE (kg) | MAPE | R² | ±10% |
|---|---:|---:|---:|---:|---:|
| Previsão constante (mediana do treino) | 32,57 | 42,43 | 22,3% | −0,002 | 33,7% |
| Previsão constante (média do treino) | 32,62 | 42,40 | 22,6% | −0,000 | 33,5% |
| MLP com PCA | 28,86 | 38,53 | 18,8% | 0,174 | 35,7% |
| XGBoost | 24,96 | 32,39 | 16,5% | 0,417 | 40,3% |
| Ridge polinomial | 24,96 | 32,28 | 16,5% | 0,420 | 40,2% |
| **ResNet18-E1** | **22,72** | 29,75 | 14,9% | 0,508 | 44,8% |
| Ablação: ResNet18-E1 sem as medidas | 24,53 | 32,15 | 16,1% | 0,425 | 41,2% |
| Ablação: mesma cabeça só com as medidas | 26,75 | 34,01 | 18,4% | 0,357 | 37,4% |

### E3: condições do protótipo

Teste final, 1.103 fotos com detecção do YOLO11, sem medidas do marcador.

| Modelo | MAE (kg) | RMSE (kg) | MAPE | R² | ±10% | 8 em 10 erram até | MAE, 5 sementes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previsão constante (mediana do desenvolvimento) | 32,68 | 42,59 | 22,4% | −0,000 | 34,2% | 54,0 kg | – |
| Ridge (medidas da máscara do YOLO11) | 29,59 | 39,83 | 19,6% | 0,125 | 37,6% | 45,7 kg | – |
| XGBoost (medidas da máscara do YOLO11) | 29,89 | 39,83 | 19,9% | 0,125 | 35,5% | 46,8 kg | – |
| **ResNet18-YOLO** (5 modelos, usada no protótipo) | **24,19** | 32,88 | 15,5% | 0,404 | 43,7% | 37,6 kg | 24,27 ± 0,12 |
| Controle de máscara (5 ResNet18, máscara de referência no treino) | 24,43 | 33,14 | 15,8% | 0,394 | 43,2% | 37,5 kg | 24,46 ± 0,07 |
| Controle de arquitetura (5 EfficientNetV2-S, 224 px) | 23,72 | 32,34 | 15,2% | 0,423 | 46,0% | 36,3 kg | 23,80 ± 0,08 |
| ResNet18-Ref (3 modelos, treinada com máscara de referência) | 25,19 | 34,07 | 16,9% | 0,360 | 43,6% | 39,7 kg | – |
| ResNet18-Ref (5 modelos) | 25,71 | 34,32 | 17,5% | 0,350 | 41,4% | 39,5 kg | 25,66 ± 0,08 |
| EffNetV2-384 (5 modelos) | 25,65 | 34,28 | 17,6% | 0,352 | 41,7% | 39,6 kg | – |

Nenhum controle diferiu da ResNet18-YOLO de forma significativa. O controle de arquitetura errou menos nas cinco sementes (0,48 ± 0,15 kg), mas o IC por animais da semente 42 inclui o zero. As colunas da esquerda são da semente de treino 42; a última, média ± desvio padrão entre as cinco sementes (42 e 1 a 4), com as mesmas dobras e o mesmo teste final. Parte das decisões foi tomada depois de consultar o teste final; esses resultados são exploratórios. Os números de E2 (lateral × traseira) e dos cenários A, B', B e C estão em `resultados/estatisticas/`.

### Protótipo

A aplicação web (Flask + React) roda o pipeline em um servidor; o celular só captura a foto e a envia pelo navegador. Os testes funcionais pela API e pela interface estão em [`resultados/testes_funcionais/`](resultados/testes_funcionais/), e a latência de ponta a ponta com fotos reais do teste final, em [`resultados/latencia/`](resultados/latencia/).

---

## Instalação

Testado com Python 3.13.3, PyTorch 2.6 (CUDA 12.4), Ultralytics 8.4, scikit-learn 1.8 e XGBoost 3.2, em um notebook com RTX 4050 de 6 GB. As versões exatas estão em [`requirements.txt`](requirements.txt).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### Modelos treinados

Os pesos não ficam no repositório. Eles estão na [release v1.1 do GitHub](https://github.com/RenanCasemiroHessel/TCC/releases/tag/v1.1), com o melhor checkpoint de cada dobra (`sv2_fold*.pth`). Descompacte na raiz do projeto; cada `.zip` recria as pastas de `modelos/` ou `arquivo/`. O `SHA256SUMS.txt` confere a integridade dos downloads (`sha256sum -c SHA256SUMS.txt`).

**Modelos usados no texto**, um `.zip` por modelo:

| Arquivo | Modelo |
|---|---|
| `modelos_r18_yolo.zip` | ResNet18-YOLO, 5 dobras, mais o `yolo11n-seg.pt` (usado pelo protótipo) |
| `modelos_r1_ref_igual_yolo.zip` | Controle de máscara |
| `modelos_r3_efnet_igual_yolo.zip` | Controle de arquitetura |
| `modelos_r18_ref_sem_dup.zip` | ResNet18-Ref, 3 dobras |
| `modelos_ef384_sem_dup.zip` | EffNetV2-384, 5 dobras |
| `modelos_e1_sem_duplicatas_cnn.zip` | ResNet18-E1, 5 dobras |
| `modelos_e1_ablacao.zip` | Ablação do E1: CNN sem as medidas (`modelos_e1_ablacao_sem-medidas`) e cabeça só com as medidas (`modelos_e1_ablacao_sem-imagem`) |
| `modelos_r18_ref_5dobras.zip` | ResNet18-Ref com 5 dobras, sementes 42 e 1 a 4 (`modelos/sementes/r18_ref_5dobras_s*`) |
| `modelos_sementes_r18_yolo.zip` | ResNet18-YOLO, sementes 1 a 4 (`modelos/sementes/r18_yolo_s*`; a semente 42 é a de `modelos_r18_yolo.zip`) |
| `modelos_sementes_ctrl_mascara.zip` | Controle de máscara, sementes 1 a 4 |
| `modelos_sementes_ctrl_arq_1.zip`, `modelos_sementes_ctrl_arq_2.zip` | Controle de arquitetura, sementes 1 e 2, e 3 e 4 |

**Todos os outros modelos treinados no projeto**, agrupados por fase (cada pacote leva também as predições e o `resultados.json` de cada modelo):

| Arquivo | Conteúdo |
|---|---|
| `modelos_finais_antigos.zip` | Primeira rodada, ainda com as fotos idênticas: EfficientNetV2-S de 384 px (`modelos_final_singleview`) e ResNet18 do E1 (`modelos_singleview_v2_sticker`); e versões anteriores (`modelos_final_v2`, `modelos_final_4fold`, MLP e modelos tabulares) |
| `busca_singleview_1.zip`, `busca_singleview_2.zip` | Busca de configurações em 3 dobras (backbones, resolução, aumentos, repetição dos pesados); inclui a ResNet18-Ref da primeira rodada (`r1_resnet18`) |
| `busca_longa_1.zip` a `busca_longa_4.zip` | Busca longa: variações de cabeça, dropout, taxas, perda, paciência, resolução 448 px, ResNet50, ConvNeXt e EfficientNetV2-M |
| `fases_anteriores_tcc1_kfold.zip` | Modelos do TCC 1 (incluindo o multi-view) e do k-fold antigo, de antes da divisão por animal |

As predições por foto de cada modelo estão no repositório, em `modelos/<modelo>/predicoes_oof.csv` (desenvolvimento, fora da dobra), `predicoes_holdout.csv` (teste final) e `uso_real.csv` (condições do protótipo), e em `resultados/predicoes/e1_predicoes_por_foto.csv` (E1). As das sementes 1 a 4 e da ResNet18-Ref de 5 dobras estão em `modelos/sementes/<modelo>_s<semente>/`, e as da ablação em `modelos/modelos_e1_ablacao_sem-medidas/` e `modelos/modelos_e1_ablacao_sem-imagem/`.

---

## Como reproduzir

Depois de preparar os dados (passo 1), um único comando roda as etapas na ordem certa, porque cada uma usa o que a anterior grava:

```bash
sh pipeline/rodar.sh                 # todos os treinos, as predições e as tabelas
sh pipeline/rodar.sh --lista         # mostra as etapas
sh pipeline/rodar.sh resnet18_yolo   # só uma etapa, pelo nome do script
sh pipeline/rodar.sh tabelas         # só as tabelas (sem a base e sem os pesos, ~1 min)
```

O nome da etapa é o do script em `pipeline/`, com ou sem o prefixo (`treinar_`, `reproduzir_`) e o `.sh`; dá para pedir várias, que rodam na ordem dada. Cada script também roda sozinho, como nas seções abaixo.

### 1. Dados e recortes

```bash
python pipeline/preparar_dataset_estendido.py    # baixa a base e lista as fotos
python pipeline/preparar_cache_singleview.py     # recortes com a máscara de referência (224 px)
python pipeline/preparar_cache_yolo.py           # recortes com a máscara do YOLO11, sem as fotos idênticas (MD5)
python pipeline/filtrar_duplicatas.py            # versões do cache de referência sem as fotos idênticas
```

### 2. Treinos

Cada script grava numa pasta nova de `modelos/` e retoma do último checkpoint se for interrompido.

| Experimento | Comando |
|---|---|
| ResNet18-YOLO (protótipo) | `sh pipeline/treinar_resnet18_yolo.sh` |
| E1 sem fotos idênticas (ResNet18-E1, Ridge, XGBoost, MLP) e controles de máscara e de arquitetura | `sh pipeline/treinar_e1_e_controles.sh` |
| ResNet18-Ref e EffNetV2-384 sem fotos idênticas (E2 e E3) e cenários A, B e C | `sh pipeline/treinar_resnet18_ref_e_effnet.sh` |
| Pedidos da revisão final: ablação do E1, sementes 1 a 4 da ResNet18-YOLO e dos controles, ResNet18-Ref com 5 dobras, cenário B' e YOLO11 no desenvolvimento | `sh pipeline/treinar_sementes_e_ablacao.sh` |

Os scripts usam o interpretador da variável `PY` (padrão: `python`), por exemplo `PY=.venv/bin/python sh pipeline/treinar_resnet18_ref_e_effnet.sh`; no Windows, rode-os pelo Git Bash ou WSL, ou copie os comandos.

Os hiperparâmetros de cada configuração estão nesses scripts e em `modelos/<modelo>/resultados.json`. A semente de treino (`--seed-treino`, padrão 42) muda a inicialização, a ordem dos lotes e os aumentos; as dobras, a validação interna e o teste final usam sementes fixas e não mudam com ela. Na GPU, com precisão mista, sem modo determinístico e com `num_workers=4`, dois treinos com a mesma semente podem não dar resultados idênticos; por isso a variação entre sementes é medida com cinco treinos, e não com um.

### 3. Tabelas do texto

Recalcula as tabelas e as figuras só a partir das predições que estão no repositório, sem a base e sem os pesos (cerca de um minuto):

```bash
sh pipeline/reproduzir_tabelas.sh
```

Para refazer também as predições e listas que essas tabelas leem (precisa da base, dos caches e dos pesos da release; cerca de 2 h na GPU):

```bash
sh pipeline/reproduzir_com_base.sh
```

| Script | O que gera | Precisa da base? |
|---|---|---|
| `estatisticas_e1.py` | tabela do E1, comparações (Wilcoxon com Holm) e ablação | não |
| `estatisticas_e2_e3.py` | vistas (E2), segmentação, cenários A/B'/B/C, H2, controles, sementes e Ref de 5 dobras (E3) | não |
| `metricas_pendentes.py` | previsão constante, RMSE, resíduos por faixa e conferência dos valores-p | não |
| `calibracao_cenario_c.py` | viés e MAPE por faixa de peso real e estimado, inclinação, "esticar" e recalibração linear (cenário C) | não |
| `figuras_texto.py` | figuras dos cenários e da dispersão da ResNet18-YOLO | não |
| `exportar_divisoes.py` | divisões por imagem e lista das 54 fotos idênticas | sim |
| `verificar_duplicatas.py` | MD5 e dHash entre e dentro dos lotes | sim |
| `tabulares_cenario_c.py` | Ridge e XGBoost com as medidas da máscara do YOLO11 | sim (cache) |
| `avaliar_cenarios_app.py` | predições dos cenários A, B', B e C no teste final (~1 h, limitado pela CPU) | sim, e pesos |
| `yolo_vaca_desenvolvimento.py` | rejeição do YOLO11 só com cow e com 5 classes no desenvolvimento | sim |
| `avaliar_uso_real.py` | predições de um modelo no caminho do aplicativo (cenário C) | sim, e pesos |
| `medir_custo.py` | tempo de uma passada de cada rede e tamanho em disco | pesos |

Regra única de avaliação: IC 95% por bootstrap dos animais, com 2.000 reamostragens; média das duas vistas aritmética, em kg; lista do teste final tirada de `resultados/divisoes/divisoes_por_imagem.csv` (`conjunto == "teste_final"`). O IC impresso pelo script de treino e gravado em `modelos/<modelo>/resultados.json` (função `resumo_oof`) reamostra fotos, e não animais, e serve só para acompanhar o treino: os IC do texto são os de `resultados/estatisticas/`.

### 4. Protótipo

```bash
cd app/frontend && npm install && npm run build && cd ../..
python app/app.py                                  # http://localhost:5000
```

Com o servidor rodando:

```bash
python pipeline/medir_latencia.py --rotulo gpu --n 200            # latência de ponta a ponta, fotos reais
python pipeline/testes_funcionais.py --externas <pasta>           # testes pela API
node pipeline/teste_interface.mjs <casos.json> <pasta de saída>   # testes da interface (Chrome sem janela)
```

---

## Organização

| Pasta | Conteúdo |
|---|---|
| `app/` | Servidor Flask e interface web do protótipo |
| `pipeline/` | Preparação dos dados, treino, inferência, avaliação e testes |
| `dados/` | CSVs da base e imagens do teste de extrapolação |
| `modelos/` | Predições, resultados e logs de cada treino (os pesos estão na release) |
| `resultados/` | Divisões, estatísticas, latência e testes funcionais usados no texto |
| `arquivo/` | Scripts e resultados das fases anteriores do projeto, e scripts que não são mais usados |

---

## Licença

O código está sob a licença MIT ([`LICENSE`](LICENSE)). A base de imagens não está no repositório e é distribuída pelos autores sob a licença CC BY 4.0. Para citar este trabalho, use [`CITATION.cff`](CITATION.cff).

## Citação da base

Acme AI. *Cattle Weight Detection Model + Dataset (12k) [BMGF-LivestockWeight-CV]*. Kaggle, 2024. Licença CC BY 4.0. Disponível em: https://www.kaggle.com/datasets/sadhliroomyprime/cattle-weight-detection-model-dataset-12k
