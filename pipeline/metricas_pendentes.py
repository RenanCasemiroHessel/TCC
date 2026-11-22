"""Métricas complementares do texto, calculadas a partir das predições salvas (nada é treinado).

1. E1: previsão constante (mediana e média dos pesos de treino de cada dobra), nas mesmas
   5 dobras e nas mesmas 4.970 fotos da ResNet18-E1, Ridge, XGBoost e MLP.
2. Cenário C (YOLO11, sem medidas do marcador), teste final, 1.103 fotos com detecção:
   RMSE dos cinco modelos e a previsão constante pela mediana dos pesos de desenvolvimento.
3. Resíduos da ResNet18-YOLO no cenário C, por faixa de peso real.
4. Comparações pareadas da ResNet18-YOLO com os controles (IC por bootstrap dos animais e
   Wilcoxon sobre o erro médio de cada animal), para conferir os valores-p do texto.

Também grava, em resultados/pendencias/, os três CSVs de entrada do calcular_pendencias.py:
e1_dobras.csv, teste_cenario_c.csv e dev_yolo.csv.

Uso: python pipeline/metricas_pendentes.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caminhos import MODELOS, RAIZ  # noqa: E402

SAIDA = os.path.join(RAIZ, "resultados", "pendencias")
CAMINHO_APP = os.path.join(RAIZ, "resultados", "caminho_app", "teste_final_caminho_real_sem_dup.csv")
FAIXAS = [(0, 100), (100, 150), (150, 200), (200, 250), (250, 300), (300, 430)]


def metricas(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = np.abs(p - y)
    pc = e / y * 100
    return dict(n=int(len(y)), mae=float(e.mean()), rmse=float(np.sqrt(((p - y) ** 2).mean())),
                mape=float(pc.mean()), r2=float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                a10=float((pc <= 10).mean() * 100), a15=float((pc <= 15).mean() * 100),
                a20=float((pc <= 20).mean() * 100), p80=float(np.percentile(e, 80)), vies=float((p - y).mean()))


def ic_foto(e, B=5000, seed=0):
    """IC 95% do MAE reamostrando fotos (no E1, uma foto por animal), como na Tabela XI."""
    idx = np.random.default_rng(seed).integers(0, len(e), (B, len(e)))
    return [float(x) for x in np.percentile(e[idx].mean(1), [2.5, 97.5])]


def ic_animal(d, chaves, B=2000, seed=0):
    """IC 95% da média de d reamostrando animais, com as fotos de cada animal juntas."""
    g = pd.DataFrame({"k": chaves, "d": d}).groupby("k")["d"].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    idx = np.random.default_rng(seed).integers(0, len(g), (B, len(g)))
    return [float(x) for x in np.percentile(s[idx].sum(1) / c[idx].sum(1), [2.5, 97.5])]


def e1():
    df = pd.read_csv(os.path.join(MODELOS, "modelos_e1_sem_duplicatas_cnn", "predicoes_oof.csv"))
    y, dobra = df.peso_real.values, df.fold.values
    out = {"n_fotos": int(len(df)), "n_animais": int(df.key.nunique())}
    for nome, f in (("mediana", np.median), ("media", np.mean)):
        p = np.empty(len(y))
        valor = {}
        for k in sorted(set(dobra)):
            constante = float(f(y[dobra != k]))
            p[dobra == k] = constante
            valor[int(k)] = constante
        e = np.abs(p - y)
        maes = [float(e[dobra == k].mean()) for k in sorted(set(dobra))]
        out[nome] = metricas(y, p) | dict(mae_dobras=[float(np.mean(maes)), float(np.std(maes, ddof=1))],
                                          ic_mae=ic_foto(e), constante_por_dobra=valor)
    cnn = df.peso_pred.values
    out["dif_constante_menos_cnn"] = {}
    for nome in ("mediana", "media"):
        p = np.array([out[nome]["constante_por_dobra"][int(k)] for k in dobra])
        d = np.abs(p - y) - np.abs(cnn - y)
        out["dif_constante_menos_cnn"][nome] = dict(dif=float(d.mean()), ic=ic_animal(d, df.key.values, B=5000),
                                                    p=float(wilcoxon(np.abs(p - y), np.abs(cnn - y)).pvalue))
    df[["key", "vista", "lote", "fold", "peso_real", "peso_pred"]].rename(
        columns={"key": "id_animal", "fold": "dobra", "peso_pred": "pred_resnet18_e1"}).to_csv(
        os.path.join(SAIDA, "e1_dobras.csv"), index=False)
    return out


def cenario_c():
    cam = pd.read_csv(CAMINHO_APP)
    u = pd.read_csv(os.path.join(MODELOS, "modelos_r18_yolo", "uso_real.csv"))[["key", "vista", "duplicata", "novo_yolo"]]
    r1 = pd.read_csv(os.path.join(MODELOS, "modelos_r1_ref_igual_yolo", "uso_real.csv"))[["key", "vista", "novo_yolo"]]
    r3 = pd.read_csv(os.path.join(MODELOS, "modelos_r3_efnet_igual_yolo", "uso_real.csv"))[["key", "vista", "novo_yolo"]]
    c = (cam.merge(u.rename(columns={"novo_yolo": "pred_resnet18_yolo"}), on=["key", "vista"], how="left")
         .merge(r1.rename(columns={"novo_yolo": "pred_ctrl_mascara"}), on=["key", "vista"], how="left")
         .merge(r3.rename(columns={"novo_yolo": "pred_ctrl_arq"}), on=["key", "vista"], how="left")
         .rename(columns={"r18_yolo": "pred_resnet18_ref", "ef_yolo": "pred_effnet384"}))
    det = c[~c.duplicata.astype(bool) & c.yolo_detectou.astype(bool)].reset_index(drop=True)
    modelos = ["pred_resnet18_yolo", "pred_ctrl_mascara", "pred_ctrl_arq", "pred_resnet18_ref", "pred_effnet384"]
    assert det[modelos].notna().all().all()
    y, g = det.peso_real.values, det.key.values

    dev = pd.read_csv(os.path.join(MODELOS, "modelos_r18_yolo", "predicoes_oof.csv"))
    out = {"n_fotos": int(len(det)), "n_animais": int(det.key.nunique()), "n_dev": int(len(dev)),
           "mediana_dev": float(dev.peso_real.median()), "media_dev": float(dev.peso_real.mean())}
    out["modelos"] = {m: metricas(y, det[m]) for m in modelos}
    out["modelos"]["constante_mediana_dev"] = metricas(y, np.full(len(y), out["mediana_dev"]))
    out["modelos"]["constante_media_dev"] = metricas(y, np.full(len(y), out["media_dev"]))

    p = det.pred_resnet18_yolo.values
    out["residuos_resnet18_yolo"] = {}
    for a, b in FAIXAS:
        mk = (y >= a) & (y < b) if b < 430 else (y >= a) & (y <= b)
        out["residuos_resnet18_yolo"][f"{a}-{b}"] = metricas(y[mk], p[mk])
    out["residuos_resnet18_yolo"]["total"] = metricas(y, p)

    out["comparacoes"] = {}
    for a, b in (("pred_ctrl_mascara", "pred_resnet18_yolo"), ("pred_ctrl_arq", "pred_resnet18_yolo"),
                 ("pred_resnet18_yolo", "pred_resnet18_ref"), ("pred_resnet18_yolo", "pred_effnet384")):
        ea, eb = np.abs(y - det[a].values), np.abs(y - det[b].values)
        d = ea - eb
        por_animal = pd.DataFrame({"k": g, "a": ea, "b": eb}).groupby("k").mean()
        out["comparacoes"][f"{a} - {b}"] = dict(
            dif=float(d.mean()), ic=ic_animal(d, g),
            p_wilcoxon_animal=float(wilcoxon(por_animal.a, por_animal.b).pvalue),
            p_wilcoxon_foto=float(wilcoxon(ea, eb).pvalue),
            animais_a_menor=int((por_animal.a < por_animal.b).sum()),
            animais_b_menor=int((por_animal.a > por_animal.b).sum()),
            mediana_dif_animal=float((por_animal.a - por_animal.b).median()))

    det[["key", "vista", "lote", "sexo_M", "peso_real"] + modelos].rename(columns={"key": "id_animal"}).to_csv(
        os.path.join(SAIDA, "teste_cenario_c.csv"), index=False)
    dev[["key", "vista", "lote", "fold", "peso_real", "peso_pred"]].rename(
        columns={"key": "id_animal", "fold": "dobra", "peso_pred": "pred_resnet18_yolo"}).to_csv(
        os.path.join(SAIDA, "dev_yolo.csv"), index=False)
    return out


def main():
    os.makedirs(SAIDA, exist_ok=True)
    res = {"e1": e1(), "cenario_c": cenario_c()}
    with open(os.path.join(SAIDA, "metricas_pendentes.json"), "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)

    E = res["e1"]
    print(f"E1: {E['n_fotos']} fotos, {E['n_animais']} animais")
    for nome in ("mediana", "media"):
        m = E[nome]
        print(f"  constante ({nome}): MAE entre dobras {m['mae_dobras'][0]:.2f} ± {m['mae_dobras'][1]:.2f} | "
              f"MAE {m['mae']:.2f} ({m['ic_mae'][0]:.2f} a {m['ic_mae'][1]:.2f}) | MAPE {m['mape']:.1f} | "
              f"RMSE {m['rmse']:.2f} | R2 {m['r2']:.3f} | ±10% {m['a10']:.1f} | valores {m['constante_por_dobra']}")
        d = E["dif_constante_menos_cnn"][nome]
        print(f"    constante − ResNet18-E1: {d['dif']:.2f} kg (IC {d['ic'][0]:.2f} a {d['ic'][1]:.2f}; p {d['p']:.2g})")
    C = res["cenario_c"]
    print(f"Cenário C: {C['n_fotos']} fotos, {C['n_animais']} animais | mediana do desenvolvimento "
          f"{C['mediana_dev']:.1f} kg ({C['n_dev']} fotos), média {C['media_dev']:.1f} kg")
    for k, m in C["modelos"].items():
        print(f"  {k:24s} MAE {m['mae']:.2f} RMSE {m['rmse']:.2f} MAPE {m['mape']:.1f} R2 {m['r2']:.3f} "
              f"±10% {m['a10']:.1f} ±20% {m['a20']:.1f} 8 em 10 {m['p80']:.1f}")
    print("  Resíduos da ResNet18-YOLO (viés = média de pred − real)")
    for k, m in C["residuos_resnet18_yolo"].items():
        print(f"    {k:8s} n {m['n']:5d} viés {m['vies']:+.1f} MAE {m['mae']:.1f} RMSE {m['rmse']:.1f} ±10% {m['a10']:.1f}")
    for k, v in C["comparacoes"].items():
        print(f"  {k}: {v['dif']:+.2f} kg (IC {v['ic'][0]:+.2f} a {v['ic'][1]:+.2f}) | Wilcoxon por animal p {v['p_wilcoxon_animal']:.3f} "
              f"| por foto p {v['p_wilcoxon_foto']:.3f} | animais em que A erra menos {v['animais_a_menor']}, B {v['animais_b_menor']} "
              f"| mediana da diferença por animal {v['mediana_dif_animal']:+.2f}")


if __name__ == "__main__":
    main()
