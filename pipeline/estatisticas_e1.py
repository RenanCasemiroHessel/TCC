"""Números do E1 do texto (Tabela XI e comparações), a partir das predições salvas. Nada é treinado.

ResNet18-E1, Ridge, XGBoost e MLP com PCA, nas mesmas 5 dobras agrupadas por animal, nas 4.970 fotos laterais
com marcador visível, sem as fotos idênticas. No E1 cada animal tem uma foto, então foto e animal coincidem.
  - MAE entre dobras (média ± desvio padrão das 5 dobras) e MAE fora da dobra com IC 95% (bootstrap das fotos)
  - diferenças de MAE para a ResNet18-E1 com IC 95% (bootstrap dos animais) e Wilcoxon pareado,
    com correção de Holm na família das três comparações (Ridge, XGBoost e MLP contra a ResNet18-E1)
A previsão constante (mediana e média do treino) está em metricas_pendentes.py.
Grava resultados/estatisticas/e1.json. Uso: python pipeline/estatisticas_e1.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caminhos import MODELOS, RAIZ  # noqa: E402

ARQ = dict(cnn="modelos_e1_sem_duplicatas_cnn/predicoes_oof.npy",
           lr="modelos_e1_sem_duplicatas_tabulares/predicoes_oof_lr.npy",
           xgb="modelos_e1_sem_duplicatas_tabulares/predicoes_oof_xgboost.npy",
           mlp="modelos_e1_sem_duplicatas_mlp/predicoes_oof_mlp.npy")
NOME = dict(cnn="ResNet18-E1", lr="Ridge polinomial", xgb="XGBoost", mlp="MLP com PCA")


def boot_animal(d, chaves, B=5000, seed=0):
    g = pd.DataFrame({"k": chaves, "d": d}).groupby("k")["d"].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    idx = np.random.default_rng(seed).integers(0, len(g), (B, len(g)))
    return [float(x) for x in np.percentile(s[idx].sum(1) / c[idx].sum(1), [2.5, 97.5])]


def boot_foto(e, B=5000, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(e), (B, len(e)))
    return [float(x) for x in np.percentile(e[idx].mean(1), [2.5, 97.5])]


def holm(ps):
    o = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for i, j in enumerate(o):
        run = max(run, (len(ps) - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


def main():
    df = pd.read_csv(os.path.join(MODELOS, "modelos_e1_sem_duplicatas_mlp", "predicoes_oof.csv"))
    y, chaves, dobra = df.peso_real.values, df.key.values, df.fold.values
    P = {}
    for k, f in ARQ.items():
        a = np.load(os.path.join(MODELOS, f))
        assert np.allclose(a[0], y), k
        P[k] = a[1]
    S = {"n_fotos": int(len(y)), "n_animais": int(len(set(chaves))), "modelos": {}, "comparacoes": {}}
    for k, p in P.items():
        e = np.abs(p - y)
        maes = [float(e[dobra == f].mean()) for f in sorted(set(dobra))]
        S["modelos"][NOME[k]] = dict(mae=float(e.mean()), mae_dobras=[float(np.mean(maes)), float(np.std(maes, ddof=1))],
                                     ic_mae=boot_foto(e), mape=float(100 * (e / y).mean()),
                                     rmse=float(np.sqrt(((p - y) ** 2).mean())),
                                     r2=float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                                     r=float(pearsonr(p, y)[0]), a10=float(100 * (e / y <= 0.10).mean()))
    e_cnn = np.abs(P["cnn"] - y)
    ps, linhas = [], []
    for k in ("lr", "xgb", "mlp"):
        e_k = np.abs(P[k] - y)
        ps.append(wilcoxon(e_k, e_cnn).pvalue)
        linhas.append((k, float((e_k - e_cnn).mean()), boot_animal(e_k - e_cnn, chaves), float(ps[-1])))
    for (k, dif, ic, p), ph in zip(linhas, holm(np.array(ps))):
        S["comparacoes"][f"{NOME[k]} − ResNet18-E1"] = dict(dif=dif, ic=ic, p=p, p_holm=float(ph))
    os.makedirs(os.path.join(RAIZ, "resultados", "estatisticas"), exist_ok=True)
    os.makedirs(os.path.join(RAIZ, "resultados", "predicoes"), exist_ok=True)
    df[["key", "vista", "lote", "fold", "peso_real"]].assign(
        resnet18_e1=P["cnn"], ridge=P["lr"], xgboost=P["xgb"], mlp_pca=P["mlp"]).rename(columns={"fold": "dobra"}).to_csv(
        os.path.join(RAIZ, "resultados", "predicoes", "e1_predicoes_por_foto.csv"), index=False)
    json.dump(S, open(os.path.join(RAIZ, "resultados", "estatisticas", "e1.json"), "w"), indent=1, ensure_ascii=False)
    print(f"E1: {S['n_fotos']} fotos, {S['n_animais']} animais")
    for k, m in S["modelos"].items():
        print(f"  {k:18s} MAE {m['mae']:.2f} ± {m['mae_dobras'][1]:.2f} (IC {m['ic_mae'][0]:.2f} a {m['ic_mae'][1]:.2f}) "
              f"MAPE {m['mape']:.1f} RMSE {m['rmse']:.2f} R2 {m['r2']:.3f} r {m['r']:.3f} ±10% {m['a10']:.1f}")
    for k, v in S["comparacoes"].items():
        print(f"  {k}: {v['dif']:+.2f} kg (IC {v['ic'][0]:.2f} a {v['ic'][1]:.2f}) p {v['p']:.2e} p_holm {v['p_holm']:.2e}")


if __name__ == "__main__":
    main()
