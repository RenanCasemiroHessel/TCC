"""Fotos duplicadas na base: MD5 (cópia exata do arquivo) e dHash de 64 bits (imagem visualmente próxima).

Lê todas as imagens dos lotes B2, B3 e B4 da base pública e grava, em resultados/divisoes/:
  hashes_imagens.csv      MD5 e dHash de cada arquivo, com lote e peso do nome
  grupos_md5.json         grupos de arquivos com o mesmo MD5 (cópias exatas) e seus pesos
  duplicatas.json         resumo: cópias exatas entre lotes, grupos por lote, distância de Hamming entre
                          o B3 e os demais lotes, e os grupos que caem na base usada (27 grupos, 54 imagens)
As 54 fotos da base usada, com o grupo de cada uma, estão em fotos_identicas_removidas.csv
(exportar_divisoes.py). A remoção em si é feita em preparar_cache_yolo.py e filtrar_duplicatas.py.
Uso: python pipeline/verificar_duplicatas.py
"""
import collections
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caminhos import BASE_BMGF, DADOS, RESULTADOS  # noqa: E402
from preparar_cache_singleview import listar_imagens  # noqa: E402

SAIDA = os.path.join(RESULTADOS, "divisoes")


def peso_de(nome, lote):
    if nome.startswith("IMG_"):
        return float("nan")  # cópia sem peso no nome (só o animal 1.0 do B2)
    return float(nome[:-4].split("_")[3 if lote == "B4" else 2])


def hashes(caminho):
    with open(caminho, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    a = np.array(ImageOps.exif_transpose(Image.open(caminho)).convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return caminho, md5, np.packbits((a[:, 1:] > a[:, :-1]).ravel()).tobytes().hex()


def main():
    os.makedirs(SAIDA, exist_ok=True)
    fs = []
    for lote in ("B2", "B3", "B4"):
        for root, _, files in os.walk(os.path.join(BASE_BMGF, lote)):
            if os.path.basename(root) == "images":
                fs += [(os.path.join(root, f), lote) for f in sorted(files) if f.endswith(".jpg")]
    print("imagens", len(fs), collections.Counter(lote for _, lote in fs))
    lote_de = dict(fs)
    with ProcessPoolExecutor() as ex:
        rs = list(ex.map(hashes, [f for f, _ in fs], chunksize=32))
    d = pd.DataFrame(rs, columns=["path", "md5", "dhash"])
    d["lote"] = d.path.map(lote_de)
    d["arquivo"] = d.path.map(os.path.basename)
    d["peso"] = [peso_de(a, lote) for a, lote in zip(d.arquivo, d.lote)]
    d.drop(columns="path").to_csv(os.path.join(SAIDA, "hashes_imagens.csv"), index=False)

    res = {"n": d.lote.value_counts().to_dict()}
    g = d[d.duplicated("md5", keep=False)]
    res["md5_entre_lotes"] = int((g.groupby("md5").lote.nunique() > 1).sum())
    linhas = [dict(lote=",".join(sorted(set(s.lote))), imagens=len(s), pesos=sorted(s.peso.dropna().tolist()),
                   arquivos=s.arquivo.tolist()) for _, s in g.groupby("md5")]
    gr = pd.DataFrame(linhas)
    gr.to_json(os.path.join(SAIDA, "grupos_md5.json"), orient="records", force_ascii=False, indent=1)
    res["por_lote"] = {lote: dict(grupos=int(len(s)), imagens=int(s.imagens.sum()),
                                  pesos_diferentes=int(sum(len(set(p)) > 1 for p in s.pesos)))
                       for lote, s in gr.groupby("lote")}

    def bits(x):
        return np.unpackbits(np.array([np.frombuffer(bytes.fromhex(v), np.uint8) for v in x]), axis=1).astype(np.int8)
    b3, outros = bits(d[d.lote == "B3"].dhash), bits(d[d.lote != "B3"].dhash)
    dist = np.concatenate([np.abs(b3[i:i + 200, None] - outros[None]).sum(-1).min(1) for i in range(0, len(b3), 200)])
    res["dhash_b3_vs_outros"] = {"n_b3": int(len(b3)), "n_outros": int(len(outros)), "dist<=5": int((dist <= 5).sum()),
                                 "dist<=10": int((dist <= 10).sum()), "menor": int(dist.min()), "mediana": float(np.median(dist))}

    # grupos que caem na base usada (fotos que entraram no cache, até 430 kg)
    cache = pd.read_csv(os.path.join(DADOS, "cache_singleview_256", "dataset_singleview_cache.csv"))
    usados = set(cache.key + "|" + cache.vista)
    arqs = {os.path.basename(img) for k, img, _, _, v, _ in listar_imagens() if f"{k}|{v}" in usados}
    atual = d[d.arquivo.isin(arqs)].drop_duplicates(["lote", "arquivo"])
    ga = atual[atual.duplicated("md5", keep=False)].groupby("md5").peso
    res["base_usada"] = {"grupos": int(ga.ngroups), "imagens": int(ga.size().sum()),
                         "pesos_diferentes": int((ga.nunique() > 1).sum())}
    json.dump(res, open(os.path.join(SAIDA, "duplicatas.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
