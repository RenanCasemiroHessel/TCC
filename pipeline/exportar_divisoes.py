"""Exporta a lista das fotos idênticas removidas e as divisões finais de cada imagem.

Saídas, em resultados/divisoes/:
  fotos_identicas_removidas.csv  as 54 fotos com MD5 repetido (27 grupos), retiradas de todos os treinos
  divisoes_por_imagem.csv        cada foto da base usada (até 430 kg), com o conjunto (teste final ou
                                 desenvolvimento) e a dobra em cada modelo; vazio quando a foto não entra

As dobras vêm das próprias predições salvas pelos treinos, então refletem exatamente o que foi usado.
Uso: python pipeline/exportar_divisoes.py
"""
import hashlib
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caminhos import DADOS, MODELOS, RAIZ  # noqa: E402
from preparar_cache_singleview import listar_imagens  # noqa: E402

SAIDA = os.path.join(RAIZ, "resultados", "divisoes")
PESO_MAX = 430
MODELOS_DOBRAS = {
    "dobra_e1": "modelos_e1_sem_duplicatas_cnn",          # E1: ResNet18-E1, Ridge, XGBoost e MLP (mesmas dobras, sem teste final)
    "dobra_resnet18_ref": "modelos_r18_ref_sem_dup",     # 3 dobras
    "dobra_effnet384": "modelos_ef384_sem_dup",          # 5 dobras
    "dobra_resnet18_yolo": "modelos_r18_yolo",           # 5 dobras
    "dobra_ctrl_mascara": "modelos_r1_ref_igual_yolo",
    "dobra_ctrl_arq": "modelos_r3_efnet_igual_yolo",
}


def md5(caminho):
    with open(caminho, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def main():
    os.makedirs(SAIDA, exist_ok=True)
    itens = [it for it in listar_imagens() if it[5] <= PESO_MAX]
    base = pd.DataFrame([dict(key=k, vista=v, lote=lote, arquivo=os.path.basename(img), peso_kg=peso, md5=md5(img))
                         for k, img, _, lote, v, peso in itens])
    # base usada: as fotos que entraram no cache (com sexo no nome e máscara do mesmo tamanho da foto)
    cache = pd.read_csv(os.path.join(DADOS, "cache_singleview_256", "dataset_singleview_cache.csv"))[["key", "vista", "sexo_M"]]
    base = base.merge(cache, on=["key", "vista"], how="inner")
    cont = base.md5.value_counts()
    base["foto_identica"] = base.md5.isin(cont[cont > 1].index)

    dup = base[base.foto_identica].copy()
    dup["grupo"] = dup.groupby("md5").ngroup() + 1
    dup["pesos_no_grupo"] = dup.groupby("md5").peso_kg.transform(lambda s: "/".join(f"{x:g}" for x in sorted(s)))
    dup = dup.sort_values(["grupo", "arquivo"])[["grupo", "md5", "lote", "arquivo", "key", "vista", "peso_kg", "pesos_no_grupo"]]
    dup.to_csv(os.path.join(SAIDA, "fotos_identicas_removidas.csv"), index=False)
    print(f"  base até {PESO_MAX} kg: {len(base)} fotos | idênticas: {len(dup)} em {dup.grupo.nunique()} grupos "
          f"({(dup.groupby('grupo').peso_kg.nunique() > 1).sum()} com pesos diferentes)")

    div = base.drop(columns="md5")
    teste = set()
    for col, pasta in MODELOS_DOBRAS.items():
        oof = pd.read_csv(os.path.join(MODELOS, pasta, "predicoes_oof.csv"))[["key", "vista", "fold"]]
        div = div.merge(oof.rename(columns={"fold": col}), on=["key", "vista"], how="left")
        h = os.path.join(MODELOS, pasta, "predicoes_holdout.csv")
        if os.path.exists(h):
            teste |= set(pd.read_csv(h).key)
    div["conjunto"] = div.key.map(lambda k: "teste_final" if k in teste else "desenvolvimento")
    div.loc[div.foto_identica, "conjunto"] = "removida_identica"
    for col in MODELOS_DOBRAS:
        div[col] = div[col].astype("Int64")
    div.to_csv(os.path.join(SAIDA, "divisoes_por_imagem.csv"), index=False)
    print(div.conjunto.value_counts().to_string())
    print(div[list(MODELOS_DOBRAS)].notna().sum().to_string())
    # o E1 é validação cruzada nas fotos com marcador, sem teste final separado; os demais nunca usam o teste final
    sem_e1 = [c for c in MODELOS_DOBRAS if c != "dobra_e1"]
    assert not div[div.conjunto == "teste_final"][sem_e1].notna().any().any(), "foto de teste com dobra"
    assert not div[div.foto_identica][list(MODELOS_DOBRAS)].notna().any().any(), "foto idêntica com dobra"


if __name__ == "__main__":
    main()
