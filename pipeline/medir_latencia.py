"""Latência de ponta a ponta do protótipo, com fotos reais do teste final.

Com o servidor do protótipo rodando (python app/app.py), envia N fotos originais do teste final
(com detecção e fora das fotos idênticas) para /predict, uma de cada vez, e mede:
  ida_volta_ms  do início do envio da foto até a resposta completa chegar ao cliente
  servidor_ms   do recebimento da foto até a resposta pronta, medido pelo próprio servidor
                (leitura e rotação EXIF, YOLO11, pré-processamento, 5 ResNet18 com espelho, resposta)
  rede_ms       ida_volta_ms − servidor_ms (envio da foto, protocolo HTTP e recebimento da resposta)

Saídas em resultados/latencia/: latencia_<rotulo>.csv (uma linha por foto) e resumo_<rotulo>.txt.
Uso: python pipeline/medir_latencia.py --rotulo gpu --n 200 [--url http://localhost:5000]
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caminhos import DADOS, RAIZ  # noqa: E402

SAIDA = os.path.join(RAIZ, "resultados", "latencia")
CSV_SERVIDOR = os.path.join(RAIZ, "app", "medicoes_servidor.csv")


def fotos_teste():
    div = pd.read_csv(os.path.join(RAIZ, "resultados", "divisoes", "divisoes_por_imagem.csv"))
    det = pd.read_csv(os.path.join(RAIZ, "resultados", "pendencias", "teste_cenario_c.csv"))[["id_animal", "vista"]]
    t = div[div.conjunto == "teste_final"].merge(det.rename(columns={"id_animal": "key"}), on=["key", "vista"])
    pares = pd.read_csv(os.path.join(DADOS, "dataset_pares_estendido.csv"))
    b3 = pd.read_csv(os.path.join(DADOS, "dataset_singleview_b3.csv"))
    caminho = {(r.key, "side"): r.side_path for r in pares.itertuples()}
    caminho |= {(r.key, "rear"): r.rear_path for r in pares.itertuples()}
    caminho |= {(r.key, "side"): r.path for r in b3.itertuples()}
    t["caminho"] = [caminho[(k, v)] for k, v in zip(t.key, t.vista)]
    return t


def resumo(s):
    return f"mediana {np.median(s):7.1f} | p95 {np.percentile(s, 95):7.1f} | média {s.mean():7.1f} | mín {s.min():6.1f} | máx {s.max():7.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotulo", required=True, help="nome da rodada, por exemplo gpu ou cpu4")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--url", default="http://localhost:5000")
    ap.add_argument("--semente", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(SAIDA, exist_ok=True)

    t = fotos_teste().sample(n=args.n, random_state=args.semente).reset_index(drop=True)
    sessao = requests.Session()
    linhas = []
    for i, r in enumerate(t.itertuples(), 1):
        with open(r.caminho, "rb") as f:
            dados = f.read()
        t0 = time.perf_counter()
        resp = sessao.post(f"{args.url}/predict", files={"imagem": (r.arquivo, dados, "image/jpeg")},
                           data={"sexo": "M" if r.sexo_M == 1 else "F"}, timeout=120)
        corpo = resp.content
        ida_volta = (time.perf_counter() - t0) * 1000
        j = resp.json()
        linhas.append(dict(key=r.key, vista=r.vista, arquivo=r.arquivo, bytes=len(dados), status=resp.status_code,
                           medicao_id=j.get("medicao_id"), peso_kg=j.get("peso_kg"), bytes_resposta=len(corpo),
                           ida_volta_ms=round(ida_volta, 1)))
        if i % 50 == 0:
            print(f"  {i}/{args.n}")

    df = pd.DataFrame(linhas)
    srv = pd.read_csv(CSV_SERVIDOR).drop_duplicates("id", keep="last")
    df = df.merge(srv[["id", "device", "largura", "altura", "leitura_ms", "yolo_ms", "modelo_ms", "resposta_ms", "servidor_ms"]],
                  left_on="medicao_id", right_on="id", how="left").drop(columns="id")
    df["rede_ms"] = (df.ida_volta_ms - df.servidor_ms).round(1)
    df.to_csv(os.path.join(SAIDA, f"latencia_{args.rotulo}.csv"), index=False)

    ok = df[df.status == 200]
    texto = [f"Rodada {args.rotulo}: {len(df)} fotos do teste final (semente {args.semente}), {len(ok)} com resposta 200, "
             f"dispositivo do servidor {ok.device.iloc[0] if len(ok) else '?'}",
             f"Fotos: {ok.largura.median():.0f}×{ok.altura.median():.0f} px (mediana), {ok.bytes.median() / 1e3:.0f} kB (mediana), "
             f"de {ok.bytes.min() / 1e3:.0f} a {ok.bytes.max() / 1e3:.0f} kB",
             "Tempos em ms:",
             f"  ponta a ponta (cliente)  {resumo(ok.ida_volta_ms)}",
             f"  servidor                 {resumo(ok.servidor_ms)}",
             f"    leitura e EXIF         {resumo(ok.leitura_ms)}",
             f"    YOLO11                 {resumo(ok.yolo_ms)}",
             f"    ResNet18 (5 + espelho) {resumo(ok.modelo_ms)}",
             f"    montagem da resposta   {resumo(ok.resposta_ms)}",
             f"  rede (ida e volta − servidor) {resumo(ok.rede_ms)}"]
    open(os.path.join(SAIDA, f"resumo_{args.rotulo}.txt"), "w").write("\n".join(texto) + "\n")
    print("\n".join(texto))


if __name__ == "__main__":
    main()
