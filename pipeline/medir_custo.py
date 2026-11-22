"""Tempo de uma passada por imagem (ms) e tamanho em disco (MB) de cada rede, com imagem sintética (Tabela XX).

Mede cada rede isoladamente: GPU, CPU com 4 threads e CPU com 1 thread (mediana de 20 passadas, descartadas
as 4 primeiras). Os totais da tabela somam essas passadas; não incluem leitura da foto, pré-processamento,
envio pela rede nem exibição. A latência de ponta a ponta do protótipo, com fotos reais, está em medir_latencia.py.
Os tempos não dependem dos pesos treinados, só da arquitetura e da resolução.
Grava resultados/custo/custo.json. Uso: python pipeline/medir_custo.py
"""
import json
import os
import sys
import time

import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caminhos import MODELOS, RESULTADOS  # noqa: E402
from pipeline_singleview import SingleViewNet  # noqa: E402

REDES = (("ResNet18", "modelos_r18_yolo"), ("EfficientNetV2-S (384 px)", "modelos_ef384_sem_dup"),
         ("EfficientNetV2-S (224 px)", "modelos_r3_efnet_igual_yolo"))


def tempo(f, n=20, ini=4):
    r = []
    for _ in range(n):
        a = time.perf_counter()
        f()
        r.append(time.perf_counter() - a)
    return float(np.median(r[ini:]) * 1000)


def main():
    R = {}
    for nome, pasta in REDES:
        p = os.path.join(MODELOS, pasta, "sv2_fold1.pth")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = SingleViewNet(len(ck["escalares"]), ck["backbone"], ck["cabeca"], ck["dropout"], pretrained=False)
        m.load_state_dict(ck["model_state_dict"])
        m.eval()
        s = ck["img_size"]
        im, es = torch.randn(1, 3, s, s), torch.zeros(1, len(ck["escalares"]))
        d = {"img": s, "params_M": sum(x.numel() for x in m.parameters()) / 1e6, "mb": os.path.getsize(p) / 1e6}
        with torch.no_grad():
            for th in (1, 4):
                torch.set_num_threads(th)
                d[f"cpu_{th}t"] = tempo(lambda: m(im, es))
            torch.set_num_threads(4)
            if torch.cuda.is_available():
                m2, im2, es2 = m.cuda(), im.cuda(), es.cuda()

                def g():
                    m2(im2, es2)
                    torch.cuda.synchronize()
                d["gpu"] = tempo(g)
        R[nome] = d
        m.cpu()
    caminho = os.path.join(MODELOS, "yolo11n-seg.pt")
    y = YOLO(caminho)
    im = np.zeros((1425, 1900, 3), np.uint8)
    im[300:1100, 300:1600] = 128
    torch.set_num_threads(4)
    R["YOLO11n-seg"] = {"cpu_4t": tempo(lambda: y(im, verbose=False, device="cpu"), 12, 2), "mb": os.path.getsize(caminho) / 1e6}
    if torch.cuda.is_available():
        R["YOLO11n-seg"]["gpu"] = tempo(lambda: y(im, verbose=False, device=0), 12, 2)
    os.makedirs(os.path.join(RESULTADOS, "custo"), exist_ok=True)
    json.dump(R, open(os.path.join(RESULTADOS, "custo", "custo.json"), "w"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
