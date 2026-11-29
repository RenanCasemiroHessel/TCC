"""
Mede um modelo como o app funciona, no teste final, e a média de duas fotos.

Só inferência. Usa as 1.107 fotos do teste final (conjunto "teste_final" de
resultados/divisoes/divisoes_por_imagem.csv, a mesma lista de todos os scripts): foto original,
máscara do segmentar() do app e nenhuma informação do marcador. Compara com a ResNet18-Ref e a
EffNetV2-384 no cenário C (resultados/caminho_app/teste_final_caminho_real_sem_dup.csv).
A média das duas vistas é aritmética, em kg, como em estatisticas_e2_e3.py; IC por bootstrap de
animais com 2.000 reamostragens.

Uso:
  python pipeline/avaliar_uso_real.py --modelos modelos/modelos_r18_yolo
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from caminhos import DADOS, MODELOS, RAIZ
from inferencia_singleview import EnsembleSingleView
from pipeline_singleview import sexo_do_arquivo
from preparar_cache_singleview import listar_imagens

sys.path.insert(0, os.path.join(RAIZ, "app"))
import app as aplicativo  # noqa: E402

from caminhos import RESULTADOS  # noqa: E402

DIVISOES = os.path.join(RESULTADOS, "divisoes", "divisoes_por_imagem.csv")
REFERENCIA = os.path.join(RESULTADOS, "caminho_app", "teste_final_caminho_real_sem_dup.csv")
BOOT = 2000


def metricas(real, pred):
    real, pred = np.asarray(real, float), np.asarray(pred, float)
    erro = np.abs(pred - real)
    return {"n": len(real), "mae": erro.mean(), "mape": (erro / real).mean() * 100,
            "r2": 1 - ((pred - real) ** 2).sum() / ((real - real.mean()) ** 2).sum(),
            "a10": (erro / real <= 0.10).mean() * 100, "a20": (erro / real <= 0.20).mean() * 100,
            "p80": np.percentile(erro, 80)}


def linha(nome, m):
    return (f"  {nome:<34s} n={m['n']:5d} | MAE {m['mae']:6.2f} kg | MAPE {m['mape']:5.1f}% | R² {m['r2']:6.3f} "
            f"| ±10% {m['a10']:5.1f}% | ±20% {m['a20']:5.1f}% | 80% até {m['p80']:5.1f} kg")


def diferenca(chaves, erro_a, erro_b):
    """Diferença pareada de MAE (A − B), com IC 95% reamostrando animais."""
    d = pd.DataFrame({"k": chaves, "d": np.asarray(erro_a) - np.asarray(erro_b)}).groupby("k")["d"].agg(["sum", "count"])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(d), (BOOT, len(d)))
    somas, contagens = d["sum"].to_numpy()[idx].sum(1), d["count"].to_numpy()[idx].sum(1)
    ic = np.percentile(somas / contagens, [2.5, 97.5])
    return f"{d['sum'].sum() / d['count'].sum():+.2f} kg (IC 95%: {ic[0]:+.2f} a {ic[1]:+.2f})"


def fundir(df, coluna):
    """Animais com lateral e traseira: uma linha por animal, com as 3 configurações."""
    d = df.dropna(subset=[coluna])
    p = d.pivot_table(index="key", columns="vista", values=coluna, aggfunc="first").dropna()
    real = d.groupby("key")["peso_real"].first().loc[p.index]
    return p.index.to_numpy(), real.to_numpy(), p["side"].to_numpy(), p["rear"].to_numpy(), \
        ((p["side"] + p["rear"]) / 2).to_numpy()


def relatorio(df, tem_ref, escrever):
    det = df.dropna(subset=["novo_yolo"])
    colunas = [("Modelo novo", "novo_yolo")]
    if tem_ref:
        colunas += [("ResNet18-Ref, 3 modelos", "r18_yolo"), ("EffNetV2-384, 5 modelos", "ef_yolo")]
        det = det.dropna(subset=["r18_yolo", "ef_yolo"])
    recortes = [("Todas as fotos", det), ("Abaixo de 250 kg", det[det.peso_real < 250]),
                ("Abaixo de 250 kg, sem B3", det[(det.peso_real < 250) & (det.lote != "B3")])]
    escrever(f"\nDetecção: {df.novo_yolo.notna().sum()} de {len(df)} fotos")
    for titulo, s in recortes:
        escrever(f"\n{titulo}")
        for nome, c in colunas:
            escrever(linha(nome, metricas(s.peso_real, s[c])))
    if tem_ref:
        escrever("\nDiferença de erro, nas mesmas fotos (negativo = o modelo novo erra menos)")
        erro = {c: np.abs(det[c] - det.peso_real).to_numpy() for _, c in colunas}
        escrever("  novo − ResNet18-Ref:     " + diferenca(det.key, erro["novo_yolo"], erro["r18_yolo"]))
        escrever("  novo − EffNetV2-384:     " + diferenca(det.key, erro["novo_yolo"], erro["ef_yolo"]))

    escrever("\nDuas fotos do mesmo animal (lateral + traseira, média aritmética em kg)")
    for nome, c in colunas:
        ch, real, lat, tra, med = fundir(det, c)
        if not len(ch):
            escrever(f"  {nome}: nenhum animal com as duas fotos")
            continue
        escrever(f"  {nome}, {len(ch)} animais")
        for rot, p in (("só lateral", lat), ("só traseira", tra), ("média das duas", med)):
            escrever(linha("  " + rot, metricas(real, p)))
        e_lat, e_tra, e_med = np.abs(lat - real), np.abs(tra - real), np.abs(med - real)
        escrever("    média − lateral:  " + diferenca(ch, e_med, e_lat))
        escrever("    média − traseira: " + diferenca(ch, e_med, e_tra))
        escrever("    lateral − traseira: " + diferenca(ch, e_lat, e_tra))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", default=os.path.join(MODELOS, "modelos_r18_yolo"))
    ap.add_argument("--limite", type=int, default=None, help="avalia só N fotos (teste)")
    args = ap.parse_args()

    div = pd.read_csv(DIVISOES)
    hold = div[div.conjunto == "teste_final"].rename(columns={"peso_kg": "peso_real"}).reset_index(drop=True)
    if args.limite:
        hold = hold.sample(args.limite, random_state=0)
    itens = {(it[0], it[4]): it for it in listar_imagens()}
    modelo = EnsembleSingleView(args.modelos, aplicativo.device)
    print(f"  {len(modelo.membros)} modelos | escalares: {modelo.escalares} | {len(hold)} fotos", flush=True)

    linhas, inicio = [], time.time()
    for i, r in enumerate(hold.itertuples(), start=1):
        _, img_path, _, lote, _, _ = itens[(r.key, r.vista)]
        img = np.array(ImageOps.exif_transpose(Image.open(img_path)).convert("RGB"))
        mascara = aplicativo.segmentar(img)
        linhas.append({"key": r.key, "vista": r.vista, "lote": lote, "peso_real": r.peso_real,
                       "arquivo": os.path.basename(img_path),
                       "novo_yolo": modelo.prever(img, mascara, sexo_do_arquivo(img_path))["peso_kg"]
                       if mascara is not None else np.nan})
        if i % 200 == 0:
            print(f"    {i}/{len(hold)} | {(time.time() - inicio) / i * 1000:.0f} ms por foto", flush=True)
    df = pd.DataFrame(linhas)

    df["duplicata"] = False  # as fotos idênticas já estão fora do teste final; coluna mantida por compatibilidade

    tem_ref = os.path.exists(REFERENCIA)
    if tem_ref:
        ref = pd.read_csv(REFERENCIA)[["key", "vista", "r18_yolo", "ef_yolo"]]
        df = df.merge(ref, on=["key", "vista"], how="left")
    df.to_csv(os.path.join(args.modelos, "uso_real.csv"), index=False)

    caminho = os.path.join(args.modelos, "uso_real_resumo.txt")
    with open(caminho, "w", encoding="utf-8") as f:
        def escrever(texto):
            print(texto, flush=True)
            f.write(texto + "\n")
        relatorio(df, tem_ref, escrever)
        escrever("\nFotos fora do treino, de 453 a 621 kg")
        for foto in sorted(glob.glob(os.path.join(DADOS, "teste_extrapolacao", "imagens", "*.jpg"))):
            nome = os.path.basename(foto)
            img = np.array(ImageOps.exif_transpose(Image.open(foto)).convert("RGB"))
            m = aplicativo.segmentar(img)
            if m is not None:
                escrever(f"  {nome:<28s} real {float(nome[:-4].split('_')[2]):5.0f} kg | "
                         f"estimado {modelo.prever(img, m, sexo_do_arquivo(foto))['peso_kg']:5.0f} kg")
    print(f"\n  Salvo em {caminho} | {(time.time() - inicio) / 60:.1f} min")


if __name__ == "__main__":
    main()
