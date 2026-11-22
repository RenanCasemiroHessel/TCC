"""
MLP com PCA (E1) — mesmos dados e mesmas 5 dobras da CNN e dos tabulares com sticker.

Mantém a configuração do MLP antigo (train_mlp.py): pixels 64x64 achatados,
padronização, PCA com 128 componentes e MLPRegressor(256, 128, 64) com parada
antecipada. Muda o que é preciso para a comparação valer:
  - usa os recortes do cache (o mesmo pré-processamento da CNN);
  - usa as 5.016 fotos com sticker visível e folds_por_animal(), como a CNN do E1;
  - padronização e PCA são ajustados só no treino de cada dobra;
  - alvo em log(peso) padronizado, como a CNN, e saída da PCA padronizada;
  - estimativa limitada à faixa de peso do treino (o antigo limitava a 50–250 kg).
Só os pixels entram no modelo, como no MLP antigo.

Uso:
  python pipeline/treinar_mlp_v2.py
  python pipeline/treinar_mlp_v2.py --limite 300 --saida /tmp/teste_mlp
"""

import argparse
import json
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from caminhos import DADOS, MODELOS
from pipeline_singleview import ESCALAR_STICKER, TAMANHO_CACHE, folds_por_animal, imprimir_resumo, metricas, resumo_oof

SEED = 42
LADO = 64


def construir():
    rede = make_pipeline(
        StandardScaler(),
        PCA(n_components=128, random_state=SEED),
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(256, 128, 64), activation="relu", learning_rate_init=1e-3,
                     max_iter=200, early_stopping=True, validation_fraction=0.1, random_state=SEED),
    )
    return TransformedTargetRegressor(regressor=rede, transformer=StandardScaler())


def pixels(caminhos):
    return np.stack([np.asarray(Image.open(c).convert("RGB").resize((LADO, LADO), Image.LANCZOS),
                                dtype=np.float32).ravel() / 255.0 for c in caminhos])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-csv", default=os.path.join(DADOS, f"cache_singleview_{TAMANHO_CACHE}",
                                                        "dataset_singleview_cache.csv"))
    ap.add_argument("--saida", default=os.path.join(MODELOS, "modelos_mlp_v2_sticker"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--limite", type=int, default=None, help="usa só N imagens (teste)")
    args = ap.parse_args()
    os.makedirs(args.saida, exist_ok=True)

    df = pd.read_csv(args.cache_csv)
    df = df[df[ESCALAR_STICKER].notna()].reset_index(drop=True)   # mesmas fotos da CNN do E1
    if args.limite:
        df = df.sample(args.limite, random_state=0).reset_index(drop=True)
    inicio = time.time()
    X = pixels(df["cache_path"])
    print(f"  MLP v2 — {args.folds} folds por animal | {len(df)} imagens | {df['key'].nunique()} animais "
          f"| {X.shape[1]} pixels | leitura {time.time() - inicio:.0f} s", flush=True)

    reais, preds, por_fold, partes = [], [], [], []
    linhas = df.reset_index().rename(columns={"index": "linha"})
    for fold, (treino_df, teste_df) in enumerate(folds_por_animal(linhas, args.folds, SEED), start=1):
        m = construir()
        y_log = np.log(treino_df["peso_kg"].to_numpy())
        m.fit(X[treino_df["linha"]], y_log)
        pred = np.exp(np.clip(m.predict(X[teste_df["linha"]]), y_log.min(), y_log.max()))
        real = teste_df["peso_kg"].to_numpy()
        reais.append(real); preds.append(pred); por_fold.append(metricas(real, pred))
        partes.append(teste_df[["key", "vista", "lote"]].assign(fold=fold, peso_real=real, peso_pred=pred))
        print(f"    Fold {fold}: MAE {por_fold[-1]['mae']:6.2f} kg | R² {por_fold[-1]['r2']:.3f} | "
              f"{m.regressor_[-1].n_iter_} iterações | {time.time() - inicio:.0f} s", flush=True)

    real, pred = np.concatenate(reais), np.concatenate(preds)
    resumo = resumo_oof(real, pred)
    print(f"\n{'=' * 60}\n  MLP com PCA ({args.folds} folds, out-of-fold)\n{'=' * 60}")
    imprimir_resumo(resumo)
    maes = [f["mae"] for f in por_fold]
    print(f"  MAE entre dobras: {np.mean(maes):.2f} ± {np.std(maes, ddof=1):.2f} kg")

    np.save(os.path.join(args.saida, "predicoes_oof_mlp.npy"), np.array([real, pred]))
    pd.concat(partes, ignore_index=True).to_csv(os.path.join(args.saida, "predicoes_oof.csv"), index=False)
    with open(os.path.join(args.saida, "resultados_mlp_v2.json"), "w") as f:
        json.dump({"MLP com PCA + sticker": {"entrada": f"pixels {LADO}x{LADO}, PCA 128, alvo log padronizado, limitado à faixa do treino", "n_imagens": len(df),
                                              "oof": resumo, "por_fold": por_fold}}, f, indent=2, default=float)
    print(f"  Resultados em: {args.saida} | {(time.time() - inicio) / 60:.1f} min")


if __name__ == "__main__":
    main()
