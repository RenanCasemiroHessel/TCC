"""
Cache para treinar como o app funciona: máscara do YOLO, sem informação do marcador.

Diferenças em relação a preparar_cache_singleview.py:
  - a máscara vem do mesmo segmentar() do app, rodado na foto original;
  - o marcador é apagado da imagem com a anotação da base, porque fotos reais não
    têm marcador, e nenhuma medida dele entra no modelo;
  - fotos idênticas (mesmo MD5) saem todas, porque várias têm pesos diferentes;
  - fotos em que o YOLO não acha animal ficam em sem_deteccao.csv.

Retomável: rodar de novo pula o que já foi processado.

Uso:
  python pipeline/preparar_cache_yolo.py
  python pipeline/preparar_cache_yolo.py --limite 60 --saida /tmp/teste_yolo
"""

import argparse
import hashlib
import os
import random
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from caminhos import DADOS, RAIZ
from pipeline_singleview import (
    TAMANHO_CACHE, escalares_mascara, mascaras, recortar_boi, remover_sticker, sexo_do_arquivo,
)
from preparar_cache_singleview import listar_imagens

sys.path.insert(0, os.path.join(RAIZ, "app"))
import app as aplicativo  # noqa: E402  (segmentar() é o mesmo do uso real)


def md5(caminho):
    with open(caminho, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def sem_duplicatas(itens):
    hashes = [md5(it[1]) for it in itens]
    contagem = pd.Series(hashes).value_counts()
    repetidos = set(contagem[contagem > 1].index)
    print(f"  Fotos idênticas: {sum(h in repetidos for h in hashes)} imagens em {len(repetidos)} grupos (removidas)")
    return [it for it, h in zip(itens, hashes) if h not in repetidos]


def processar(item, pasta_imgs, tamanho):
    key, img_path, mask_path, lote, vista, peso = item
    sexo = sexo_do_arquivo(img_path)
    if sexo is None:
        return None
    img = np.array(ImageOps.exif_transpose(Image.open(img_path)).convert("RGB"))
    anotacao = np.array(Image.open(mask_path).convert("RGB"))
    if img.shape[:2] != anotacao.shape[:2]:
        return None
    corpo = aplicativo.segmentar(img)
    if corpo is None:
        return None
    cattle, sticker = mascaras(anotacao, lote)
    limpa, _ = remover_sticker(img, cattle, sticker)
    destino = os.path.join(pasta_imgs, f"{key}_{vista}.jpg")
    recortar_boi(limpa, corpo, tamanho).save(destino, quality=95)
    return {"key": key, "cache_path": destino, "peso_kg": float(peso), "lote": lote, "vista": vista,
            "sexo_M": sexo, "log_sticker_ratio": np.nan, **escalares_mascara(corpo)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default=os.path.join(DADOS, f"cache_singleview_yolo_{TAMANHO_CACHE}"))
    ap.add_argument("--tamanho", type=int, default=TAMANHO_CACHE)
    ap.add_argument("--peso-max", type=float, default=430.0)
    ap.add_argument("--limite", type=int, default=None, help="processa só N imagens sorteadas (teste)")
    args = ap.parse_args()

    pasta_imgs = os.path.join(args.saida, "imagens")
    os.makedirs(pasta_imgs, exist_ok=True)
    csv_path = os.path.join(args.saida, "dataset_singleview_cache.csv")
    falhas_path = os.path.join(args.saida, "sem_deteccao.csv")

    itens = sem_duplicatas([it for it in listar_imagens() if it[5] <= args.peso_max])
    if args.limite:
        itens = random.Random(0).sample(itens, args.limite)

    linhas = pd.read_csv(csv_path).to_dict("records") if os.path.exists(csv_path) else []
    falhas = pd.read_csv(falhas_path).to_dict("records") if os.path.exists(falhas_path) else []
    feitos = {(d["key"], d["vista"]) for d in linhas + falhas}
    pendentes = [it for it in itens if (it[0], it[4]) not in feitos]
    print(f"  {len(itens)} imagens | {len(feitos)} já feitas | {len(pendentes)} pendentes -> {args.saida}", flush=True)

    def salvar():
        pd.DataFrame(linhas).to_csv(csv_path, index=False)
        pd.DataFrame(falhas, columns=["key", "vista", "lote", "peso_kg", "arquivo"]).to_csv(falhas_path, index=False)

    inicio = time.time()
    for i, item in enumerate(pendentes, start=1):
        linha = processar(item, pasta_imgs, args.tamanho)
        if linha is None:
            falhas.append({"key": item[0], "vista": item[4], "lote": item[3], "peso_kg": item[5],
                           "arquivo": os.path.basename(item[1])})
        else:
            linhas.append(linha)
        if i % 500 == 0:
            salvar()
            print(f"    {i}/{len(pendentes)} | {(time.time() - inicio) / i * 1000:.0f} ms por imagem", flush=True)
    salvar()

    df = pd.DataFrame(linhas)
    print(f"\n  Válidas: {len(df)} de {df['key'].nunique()} animais | sem animal detectado: {len(falhas)}")
    print(f"  Vista: {df['vista'].value_counts().to_dict()} | Lote: {df['lote'].value_counts().to_dict()}")
    print(f"  Tempo: {(time.time() - inicio) / 60:.1f} min | CSV: {csv_path}")


if __name__ == "__main__":
    main()
