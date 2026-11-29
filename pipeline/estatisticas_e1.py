"""Números do E1 do texto (Tabela XI e comparações), a partir das predições salvas. Nada é treinado.

ResNet18-E1, Ridge, XGBoost e MLP com PCA, nas mesmas 5 dobras agrupadas por animal, nas 4.970 fotos laterais
com marcador visível, sem as fotos idênticas. No E1 cada animal tem uma foto, então foto e animal coincidem.
  - MAE entre dobras (média ± desvio padrão das 5 dobras) e MAE fora da dobra com IC 95% (bootstrap das fotos)
  - diferenças de MAE para a ResNet18-E1 com IC 95% (bootstrap dos animais) e Wilcoxon pareado,
    com correção de Holm na família das três comparações (Ridge, XGBoost e MLP contra a ResNet18-E1)
  - ablação (se os treinos existirem): CNN sem as medidas e a mesma cabeça só com as medidas, contra a ResNet18-E1
A previsão constante (mediana e média do treino) está em metricas_pendentes.py.
Lê resultados/predicoes/e1_predicoes_por_foto.csv, que está no repositório (as predições .npy de modelos/ não
estão). Com --de-modelos, refaz esse CSV a partir de modelos/ antes (precisa dos treinos).
Todos os IC usam 2.000 reamostragens. Grava resultados/estatisticas/e1.json. Uso: python pipeline/estatisticas_e1.py
"""
import argparse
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
NOME = dict(cnn="ResNet18-E1", lr="Ridge polinomial", xgb="XGBoost", mlp="MLP com PCA",
            sem_medidas="CNN sem as medidas", sem_imagem="Cabeça só com as medidas")
COL = dict(cnn="resnet18_e1", lr="ridge", xgb="xgboost", mlp="mlp_pca", sem_medidas="ablacao_sem_medidas",
           sem_imagem="ablacao_sem_imagem")
ABLACAO = dict(sem_medidas="modelos_e1_ablacao_sem-medidas", sem_imagem="modelos_e1_ablacao_sem-imagem")
CSV = os.path.join(RAIZ, "resultados", "predicoes", "e1_predicoes_por_foto.csv")
B = 2000


def boot_animal(d, chaves, seed=0):
    g = pd.DataFrame({"k": chaves, "d": d}).groupby("k")["d"].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    idx = np.random.default_rng(seed).integers(0, len(g), (B, len(g)))
    return [float(x) for x in np.percentile(s[idx].sum(1) / c[idx].sum(1), [2.5, 97.5])]


def boot_foto(e, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(e), (B, len(e)))
    return [float(x) for x in np.percentile(e[idx].mean(1), [2.5, 97.5])]


def holm(ps):
    o = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for i, j in enumerate(o):
        run = max(run, (len(ps) - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


def refazer_csv():
    """Junta as predições fora da dobra salvas em modelos/ (precisa dos treinos) no CSV do repositório."""
    df = pd.read_csv(os.path.join(MODELOS, "modelos_e1_sem_duplicatas_mlp", "predicoes_oof.csv"))
    y = df.peso_real.values
    out = df[["key", "vista", "lote", "fold", "peso_real"]].rename(columns={"fold": "dobra"})
    for k, f in ARQ.items():
        a = np.load(os.path.join(MODELOS, f))
        assert np.allclose(a[0], y), k
        out[COL[k]] = a[1]
    for k, pasta in ABLACAO.items():
        caminho = os.path.join(MODELOS, pasta, "predicoes_oof.csv")
        if os.path.exists(caminho):
            ab = pd.read_csv(caminho)[["key", "vista", "fold", "peso_real", "peso_pred"]]
            m = out.merge(ab, on=["key", "vista"], how="left")
            assert m.peso_pred.notna().all() and (m.fold == m.dobra).all() and np.allclose(m.peso_real_x, m.peso_real_y), k
            out[COL[k]] = m.peso_pred.values
    os.makedirs(os.path.dirname(CSV), exist_ok=True)
    out.to_csv(CSV, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--de-modelos", action="store_true", help="refaz o CSV de predições a partir de modelos/")
    if ap.parse_args().de_modelos:
        refazer_csv()
    df = pd.read_csv(CSV)
    y, chaves, dobra = df.peso_real.values, df.key.values, df.dobra.values
    P = {k: df[c].values for k, c in COL.items() if c in df.columns}
    S = {"n_fotos": int(len(y)), "n_animais": int(len(set(chaves))), "modelos": {}, "comparacoes": {}, "ablacao": {}}
    for k, p in P.items():
        e = np.abs(p - y)
        maes = [float(e[dobra == f].mean()) for f in sorted(set(dobra))]
        S["modelos"][NOME[k]] = dict(mae=float(e.mean()), mae_dobras=[float(np.mean(maes)), float(np.std(maes, ddof=1))],
                                     ic_mae=boot_foto(e), mape=float(100 * (e / y).mean()),
                                     rmse=float(np.sqrt(((p - y) ** 2).mean())),
                                     r2=float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                                     r=float(pearsonr(p, y)[0]), a10=float(100 * (e / y <= 0.10).mean()))
    e_cnn = np.abs(P["cnn"] - y)
    for familia, chaves_fam in (("comparacoes", ("lr", "xgb", "mlp")), ("ablacao", ("sem_medidas", "sem_imagem"))):
        ps, linhas = [], []
        for k in chaves_fam:
            if k not in P:
                continue
            e_k = np.abs(P[k] - y)
            ps.append(wilcoxon(e_k, e_cnn).pvalue)
            linhas.append((k, float((e_k - e_cnn).mean()), boot_animal(e_k - e_cnn, chaves), float(ps[-1])))
        for (k, dif, ic, p), ph in zip(linhas, holm(np.array(ps)) if ps else []):
            S[familia][f"{NOME[k]} − ResNet18-E1"] = dict(dif=dif, ic=ic, p=p, p_holm=float(ph))
    os.makedirs(os.path.join(RAIZ, "resultados", "estatisticas"), exist_ok=True)
    json.dump(S, open(os.path.join(RAIZ, "resultados", "estatisticas", "e1.json"), "w"), indent=1, ensure_ascii=False)
    print(f"E1: {S['n_fotos']} fotos, {S['n_animais']} animais")
    for k, m in S["modelos"].items():
        print(f"  {k:18s} MAE {m['mae']:.2f} ± {m['mae_dobras'][1]:.2f} (IC {m['ic_mae'][0]:.2f} a {m['ic_mae'][1]:.2f}) "
              f"MAPE {m['mape']:.1f} RMSE {m['rmse']:.2f} R2 {m['r2']:.3f} r {m['r']:.3f} ±10% {m['a10']:.1f}")
    for k, v in {**S["comparacoes"], **S["ablacao"]}.items():
        print(f"  {k}: {v['dif']:+.2f} kg (IC {v['ic'][0]:.2f} a {v['ic'][1]:.2f}) p {v['p']:.2e} p_holm {v['p_holm']:.2e}")


if __name__ == "__main__":
    main()
