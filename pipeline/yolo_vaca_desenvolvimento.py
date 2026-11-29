"""Detecção do YOLO11 nas 6.304 fotos do desenvolvimento: só a classe cow e as 5 classes de animal do app.

Responde se a escolha das 5 classes (feita olhando o teste final) também se sustenta nas fotos de
desenvolvimento. Só inferência, sem pesos treinados aqui. Lista de fotos: conjunto "desenvolvimento" de
resultados/divisoes/divisoes_por_imagem.csv.
Saídas: resultados/caminho_app/yolo_desenvolvimento.csv e yolo_desenvolvimento_resumo.txt.
Uso: python pipeline/yolo_vaca_desenvolvimento.py (alguns minutos na GPU)
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caminhos import RAIZ, RESULTADOS  # noqa: E402
from preparar_cache_singleview import listar_imagens  # noqa: E402

sys.path.insert(0, os.path.join(RAIZ, "app"))
import app as A  # noqa: E402

VACA = 19  # índice da classe cow no COCO
SAIDA = os.path.join(RESULTADOS, "caminho_app")


def main():
    div = pd.read_csv(os.path.join(RESULTADOS, "divisoes", "divisoes_por_imagem.csv"))
    dev = div[div.conjunto == "desenvolvimento"]
    caminhos = {(k, v): img for k, img, _m, _l, v, _p in listar_imagens()}
    yolo = A.carregar_yolo()
    linhas, t0 = [], time.time()
    for i, r in enumerate(dev.itertuples(), start=1):
        img = np.array(ImageOps.exif_transpose(Image.open(caminhos[(r.key, r.vista)])).convert("RGB"))
        res = yolo(img[..., ::-1].copy(), conf=0.25, classes=[VACA], verbose=False)[0]
        mascara, classe = A.segmentar_com_classe(img)
        linhas.append(dict(key=r.key, vista=r.vista, lote=r.lote, peso_kg=r.peso_kg,
                           so_vaca=res.masks is not None and len(res.masks) > 0,
                           cinco_classes=mascara is not None, classe=classe))
        if i % 500 == 0:
            print(f"  {i}/{len(dev)} | {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(linhas)
    os.makedirs(SAIDA, exist_ok=True)
    df.to_csv(os.path.join(SAIDA, "yolo_desenvolvimento.csv"), index=False)

    nomes = A.carregar_yolo().names
    with open(os.path.join(SAIDA, "yolo_desenvolvimento_resumo.txt"), "w", encoding="utf-8") as f:
        def escrever(t):
            print(t)
            f.write(t + "\n")
        n = len(df)
        escrever(f"Fotos do desenvolvimento: {n}")
        escrever(f"  só cow:     detectou {df.so_vaca.sum()} ({df.so_vaca.mean() * 100:.1f}%), "
                 f"rejeitou {n - df.so_vaca.sum()} ({(1 - df.so_vaca.mean()) * 100:.1f}%)")
        escrever(f"  5 classes:  detectou {df.cinco_classes.sum()} ({df.cinco_classes.mean() * 100:.1f}%), "
                 f"rejeitou {n - df.cinco_classes.sum()} ({(1 - df.cinco_classes.mean()) * 100:.1f}%)")
        escrever("  classe da maior máscara (5 classes): " + ", ".join(
            f"{nomes[int(c)]} {q}" for c, q in df.classe.dropna().value_counts().items()))
        for (titulo, s) in (("por vista", df.groupby("vista")), ("por lote", df.groupby("lote"))):
            escrever(f"  {titulo}:")
            for nome, g in s:
                escrever(f"    {nome}: n={len(g)} | rejeição só cow {(1 - g.so_vaca.mean()) * 100:.1f}% | "
                         f"5 classes {(1 - g.cinco_classes.mean()) * 100:.1f}%")
    print(f"fim, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
