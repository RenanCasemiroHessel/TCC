"""Ridge polinomial e XGBoost no cenário C: medidas da máscara do YOLO11, sem marcador, as duas vistas.

Responde se a CNN ainda supera as linhas de base tabulares nas condições do protótipo. Mesmos
hiperparâmetros e mesmas medidas do E1 (treinar_tabulares_v2.py), sem a medida do marcador e com a vista
como variável. As medidas vêm do cache do YOLO11 (preparar_cache_yolo.py), que usa o mesmo segmentar() do
aplicativo. Treino: as fotos do desenvolvimento; teste: as fotos do teste final com detecção.
Também calcula as predições fora da dobra no desenvolvimento, com as dobras da ResNet18-YOLO.
Saídas: resultados/caminho_app/tabulares_cenario_c_teste.csv e tabulares_cenario_c_dev.csv.
Uso: python pipeline/tabulares_cenario_c.py (segundos, CPU)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caminhos import DADOS, RESULTADOS  # noqa: E402
from treinar_tabulares_v2 import FEATURES_BASE, modelos  # noqa: E402

SLUG = {"Regressão Linear": "ridge", "XGBoost": "xgboost"}


def main():
    cache = pd.read_csv(os.path.join(DADOS, "cache_singleview_yolo_256", "dataset_singleview_cache.csv"))
    cache["vista_side"] = (cache["vista"] == "side").astype(float)
    div = pd.read_csv(os.path.join(RESULTADOS, "divisoes", "divisoes_por_imagem.csv"))
    df = cache.merge(div[["key", "vista", "conjunto", "dobra_resnet18_yolo"]], on=["key", "vista"], how="inner")
    dev = df[df.conjunto == "desenvolvimento"].reset_index(drop=True)
    teste = df[df.conjunto == "teste_final"].reset_index(drop=True)
    print(f"  medidas: {FEATURES_BASE}\n  desenvolvimento {len(dev)} fotos | teste final {len(teste)} fotos")

    saida_teste = teste[["key", "vista", "lote", "peso_kg"]].rename(columns={"peso_kg": "peso_real"})
    saida_dev = dev[["key", "vista", "lote", "dobra_resnet18_yolo", "peso_kg"]].rename(
        columns={"peso_kg": "peso_real", "dobra_resnet18_yolo": "dobra"})
    for nome, construir in modelos().items():
        m = construir()
        m.fit(dev[FEATURES_BASE].to_numpy(), np.log(dev["peso_kg"].to_numpy()))
        saida_teste[SLUG[nome]] = np.exp(m.predict(teste[FEATURES_BASE].to_numpy()))
        oof = np.full(len(dev), np.nan)
        for f in sorted(dev.dobra_resnet18_yolo.unique()):
            tr, te = dev.dobra_resnet18_yolo != f, dev.dobra_resnet18_yolo == f
            m = construir()
            m.fit(dev.loc[tr, FEATURES_BASE].to_numpy(), np.log(dev.loc[tr, "peso_kg"].to_numpy()))
            oof[te.to_numpy()] = np.exp(m.predict(dev.loc[te, FEATURES_BASE].to_numpy()))
        saida_dev[SLUG[nome]] = oof
        e_t = np.abs(saida_teste[SLUG[nome]] - saida_teste.peso_real)
        e_d = np.abs(oof - saida_dev.peso_real)
        print(f"  {nome:18s} teste final MAE {e_t.mean():.2f} kg | desenvolvimento fora da dobra MAE {e_d.mean():.2f} kg")
    os.makedirs(os.path.join(RESULTADOS, "caminho_app"), exist_ok=True)
    saida_teste.to_csv(os.path.join(RESULTADOS, "caminho_app", "tabulares_cenario_c_teste.csv"), index=False)
    saida_dev.to_csv(os.path.join(RESULTADOS, "caminho_app", "tabulares_cenario_c_dev.csv"), index=False)


if __name__ == "__main__":
    main()
