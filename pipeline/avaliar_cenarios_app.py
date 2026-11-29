"""Cenários A, B e C do E3 no teste final, com os modelos treinados com máscara de referência. Só inferência.

Para cada uma das 1.107 fotos do teste final (conjunto "teste_final" de resultados/divisoes/divisoes_por_imagem.csv),
com a ResNet18-Ref (3 modelos) e a EffNetV2-384 (5 modelos), ambas treinadas sem as fotos idênticas:
  cenário A  máscara de referência, com as medidas do marcador, marcador apagado da foto  (*_manual_sticker)
  cenário B' máscara de referência, sem as medidas do marcador, marcador apagado da foto  (*_manual_apagado)
  cenário B  máscara de referência, sem as medidas do marcador, marcador visível na foto  (*_manual_sem_sticker)
  cenário C  máscara do YOLO11 (5 classes), sem medidas do marcador   (colunas *_yolo)
Registra também se o YOLO11 detectou o animal só com a classe cow e com as 5 classes, e o IoU e o Dice da
máscara automática contra a de referência. Por fim, estima as 6 fotos acima de 430 kg (fora dos treinos).
As predições da ResNet18-YOLO e dos controles no cenário C vêm de avaliar_uso_real.py.
Saídas em resultados/caminho_app/. Uso: python pipeline/avaliar_cenarios_app.py (cerca de 15 min na GPU)
"""
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caminhos import DADOS, MODELOS, RAIZ, RESULTADOS  # noqa: E402
from inferencia_singleview import EnsembleSingleView  # noqa: E402
from pipeline_singleview import mascaras, remover_sticker, sexo_do_arquivo  # noqa: E402
from preparar_cache_singleview import listar_imagens  # noqa: E402

sys.path.insert(0, os.path.join(RAIZ, "app"))
import app as A  # noqa: E402  (segmentar() é o mesmo do protótipo)

SAIDA = os.path.join(RESULTADOS, "caminho_app")


def main():
    os.makedirs(SAIDA, exist_ok=True)
    div = pd.read_csv(os.path.join(RESULTADOS, "divisoes", "divisoes_por_imagem.csv"))
    teste = div[div.conjunto == "teste_final"].rename(columns={"peso_kg": "peso_real"})
    it = {(k, v): (img, msk, lote) for k, img, msk, lote, v, _ in listar_imagens()}
    ef = EnsembleSingleView(os.path.join(MODELOS, "modelos_ef384_sem_dup"), A.device)
    r18 = EnsembleSingleView(os.path.join(MODELOS, "modelos_r18_ref_sem_dup"), A.device)
    yolo = A.carregar_yolo()
    linhas, t0 = [], time.time()
    for i, r in enumerate(teste.itertuples()):
        ip, mp, lote = it[(r.key, r.vista)]
        img = np.array(ImageOps.exif_transpose(Image.open(ip)).convert("RGB"))
        cat, sti = mascaras(np.array(Image.open(mp).convert("RGB")), lote)
        sx = sexo_do_arquivo(ip)
        gt = cat | sti
        img_ap, cat_ap = remover_sticker(img, cat, sti)  # marcador apagado uma vez, usado em A e B'
        d = dict(key=r.key, vista=r.vista, lote=lote, sexo_M=sx, peso_real=r.peso_real, arquivo=os.path.basename(ip))
        for nome, ens in (("ef", ef), ("r18", r18)):
            d[f"{nome}_manual_sticker"] = ens.prever(img_ap, cat_ap, sx, sti, ja_apagado=True)["peso_kg"]
            d[f"{nome}_manual_apagado"] = ens.prever(img_ap, cat_ap, sx, sti, medir_marcador=False,
                                                     ja_apagado=True)["peso_kg"]
            d[f"{nome}_manual_sem_sticker"] = ens.prever(img, gt, sx)["peso_kg"]
        res = yolo(img[..., ::-1].copy(), conf=0.25, classes=[19], verbose=False)[0]
        d["yolo_so_vaca"] = res.masks is not None and len(res.masks) > 0
        m = A.segmentar(img)
        d["yolo_detectou"] = m is not None
        if m is not None:
            for nome, ens in (("ef", ef), ("r18", r18)):
                d[f"{nome}_yolo"] = ens.prever(img, m, sx)["peso_kg"]
            inter = (m & gt).sum()
            d["iou"] = inter / (m | gt).sum()
            d["dice"] = 2 * inter / (m.sum() + gt.sum())
        linhas.append(d)
        if (i + 1) % 100 == 0:
            print(i + 1, round(time.time() - t0), "s", flush=True)
    pd.DataFrame(linhas).to_csv(os.path.join(SAIDA, "teste_final_caminho_real_sem_dup.csv"), index=False)

    linhas = []
    for f in sorted(glob.glob(os.path.join(DADOS, "teste_extrapolacao", "imagens", "*.jpg"))):
        n = os.path.basename(f)
        img = np.array(ImageOps.exif_transpose(Image.open(f)).convert("RGB"))
        m, sx = A.segmentar(img), sexo_do_arquivo(f)
        linhas.append(dict(arquivo=n, peso_real=float(n[:-4].split("_")[2]),
                           ef_yolo=ef.prever(img, m, sx)["peso_kg"] if m is not None else None,
                           r18_yolo=r18.prever(img, m, sx)["peso_kg"] if m is not None else None))
    pd.DataFrame(linhas).to_csv(os.path.join(SAIDA, "extrapolacao_acima_430kg_sem_dup.csv"), index=False)
    print(pd.DataFrame(linhas), "\nfim", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
