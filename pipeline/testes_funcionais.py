"""Testes funcionais do protótipo pela API (/predict), com o servidor rodando (python app/app.py).

Casos testados:
  valida        fotos do teste final com detecção: o servidor devolve peso, faixa, margem e as duas imagens;
                a estimativa é comparada com a da avaliação (Tabela XVII)
  sem_animal    fotos sem nenhum animal: deve recusar (HTTP 422) e pedir outra foto
  outro_animal  fotos de cachorro, cavalo, ovelha e cabra: não há bloqueio; registra o peso e o aviso de espécie
  varios        fotos com mais de um animal: o pipeline usa a maior instância
  fora_faixa    fotos cuja estimativa sai de treino_min a treino_max: o resultado traz o aviso de faixa
O histórico do rebanho e do animal fica no navegador (localStorage) e não passa pela API; ele é testado
na interface, à parte.

As fotos externas (Wikimedia Commons) não vão para o repositório: a pasta delas é passada em --externas,
com um fontes.csv (caso, arquivo, titulo, url, licenca).
Saídas em resultados/testes_funcionais/: testes_funcionais.csv e resumo.txt.
Uso: python pipeline/testes_funcionais.py --externas <pasta> [--url http://localhost:5000]
"""
import argparse
import io
import os
import sys

import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caminhos import DADOS, RAIZ  # noqa: E402
from pipeline_singleview import mascaras  # noqa: E402

SAIDA = os.path.join(RAIZ, "resultados", "testes_funcionais")
SEMENTE = 0


def jpeg(img):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def caminhos_base():
    pares = pd.read_csv(os.path.join(DADOS, "dataset_pares_estendido.csv"))
    b3 = pd.read_csv(os.path.join(DADOS, "dataset_singleview_b3.csv"))
    c = {(r.key, "side"): (r.side_path, r.side_mask) for r in pares.itertuples()}
    c |= {(r.key, "rear"): (r.rear_path, r.rear_mask) for r in pares.itertuples()}
    c |= {(r.key, "side"): (r.path, r.mask) for r in b3.itertuples()}
    return c


def recorte_sem_animal(img_path, mask_path, lote):
    """Faixa lateral da própria foto que não toca a máscara de referência do animal nem o marcador."""
    img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
    boi, marcador = mascaras(np.array(Image.open(mask_path).convert("RGB")), lote)
    ocupado = np.where((boi | marcador).any(axis=0))[0]
    if len(ocupado) == 0:
        return None
    esq, dir_ = ocupado.min(), img.width - ocupado.max() - 1
    if max(esq, dir_) < 0.25 * img.width:
        return None
    margem = 10
    caixa = (0, 0, esq - margem, img.height) if esq >= dir_ else (ocupado.max() + margem, 0, img.width, img.height)
    return img.crop(caixa)


def enviar(sessao, url, nome, dados, sexo="F"):
    r = sessao.post(f"{url}/predict", files={"imagem": (nome, dados, "image/jpeg")}, data={"sexo": sexo}, timeout=120)
    j = r.json()
    fora = None
    if r.status_code == 200:
        fora = bool(j["peso_kg"] < j["treino_min"] or j["peso_kg"] > j["treino_max"])
    return dict(status=r.status_code, peso_kg=j.get("peso_kg"), faixa=j.get("faixa"), margem_kg=j.get("margem_kg"),
                bovino_confirmado=j.get("bovino_confirmado"), aviso_faixa=fora, erro=j.get("erro"),
                campos_ok=all(k in j for k in ("peso_kg", "faixa", "margem_kg", "treino_min", "treino_max",
                                                "img_original", "img_segmentada")) if r.status_code == 200 else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--externas", required=True, help="pasta com as fotos externas e o fontes.csv")
    ap.add_argument("--url", default="http://localhost:5000")
    ap.add_argument("--n-validas", type=int, default=100)
    args = ap.parse_args()
    os.makedirs(SAIDA, exist_ok=True)
    sessao = requests.Session()
    cam = caminhos_base()
    teste = pd.read_csv(os.path.join(RAIZ, "resultados", "pendencias", "teste_cenario_c.csv"))
    div = pd.read_csv(os.path.join(RAIZ, "resultados", "divisoes", "divisoes_por_imagem.csv"))[["key", "vista", "arquivo"]]
    teste = teste.merge(div.rename(columns={"key": "id_animal"}), on=["id_animal", "vista"])
    linhas = []

    def registrar(caso, origem, nome, dados, sexo="F", **extra):
        linhas.append(dict(caso=caso, origem=origem, foto=nome) | enviar(sessao, args.url, nome, dados, sexo) | extra)

    # 1. fotos válidas do teste final
    for r in teste.sample(n=args.n_validas, random_state=SEMENTE).itertuples():
        with open(cam[(r.id_animal, r.vista)][0], "rb") as f:
            registrar("valida", "teste final da base", r.arquivo, f.read(), "M" if r.sexo_M == 1 else "F",
                      peso_avaliacao=round(r.pred_resnet18_yolo, 1), peso_real=r.peso_real)

    # 2. sem animal: imagens de exemplo do Ultralytics e faixas da própria base sem o animal
    import ultralytics
    assets = os.path.join(os.path.dirname(ultralytics.__file__), "assets")
    for f in ("bus.jpg", "zidane.jpg"):
        with open(os.path.join(assets, f), "rb") as fh:
            registrar("sem_animal", "exemplo do Ultralytics (pessoas, ônibus)", f, fh.read())
    feitos = 0
    for r in teste.sample(frac=1, random_state=SEMENTE).itertuples():
        img_path, mask_path = cam[(r.id_animal, r.vista)]
        corte = recorte_sem_animal(img_path, mask_path, r.lote)
        if corte is None:
            continue
        registrar("sem_animal", "faixa da foto da base sem o animal", f"recorte_{r.arquivo}", jpeg(corte))
        feitos += 1
        if feitos == 5:
            break

    # 3 e 4. fotos externas: outros animais e rebanhos
    fontes = pd.read_csv(os.path.join(args.externas, "fontes.csv"))
    for r in fontes.itertuples():
        caso = "varios" if r.caso.startswith("rebanho") else "outro_animal"
        with open(os.path.join(args.externas, r.arquivo), "rb") as f:
            registrar(caso, f"Wikimedia Commons ({r.licenca})", r.arquivo, f.read())

    # 4. fotos da base com mais de um animal detectado pelo YOLO11
    sys.path.insert(0, os.path.join(RAIZ, "app"))
    import app as aplicativo
    yolo = aplicativo.carregar_yolo()
    varios = []
    for r in teste.itertuples():
        img = np.array(ImageOps.exif_transpose(Image.open(cam[(r.id_animal, r.vista)][0])).convert("RGB"))
        res = yolo(img[..., ::-1].copy(), conf=0.25, classes=aplicativo.CLASSES_ANIMAL, verbose=False)[0]
        n = 0 if res.masks is None else len(res.masks)
        if n >= 2:
            varios.append((r, n))
    for r, n in varios[:10]:
        with open(cam[(r.id_animal, r.vista)][0], "rb") as f:
            registrar("varios", f"teste final da base ({n} instâncias detectadas)", r.arquivo, f.read(),
                      "M" if r.sexo_M == 1 else "F", peso_avaliacao=round(r.pred_resnet18_yolo, 1), peso_real=r.peso_real)

    # 5. estimativas fora da faixa (pela avaliação) e fotos acima de 430 kg, fora de todos os treinos
    fora = teste[(teste.pred_resnet18_yolo < 90) | (teste.pred_resnet18_yolo > 248)]
    for r in fora.itertuples():
        with open(cam[(r.id_animal, r.vista)][0], "rb") as f:
            registrar("fora_faixa", "teste final da base", r.arquivo, f.read(), "M" if r.sexo_M == 1 else "F",
                      peso_avaliacao=round(r.pred_resnet18_yolo, 1), peso_real=r.peso_real)
    pesados = pd.read_csv(os.path.join(RAIZ, "resultados", "caminho_app", "extrapolacao_acima_430kg_sem_dup.csv"))
    pasta_ext = os.path.join(DADOS, "teste_extrapolacao")
    for r in pesados.itertuples():
        achados = [os.path.join(d, f) for d, _, fs in os.walk(pasta_ext) for f in fs if f == r.arquivo]
        if achados:
            with open(achados[0], "rb") as f:
                registrar("fora_faixa", "foto acima de 430 kg (fora dos treinos)", r.arquivo, f.read(),
                          "M" if r.arquivo.endswith("_M.jpg") else "F", peso_real=r.peso_real)

    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(SAIDA, "testes_funcionais.csv"), index=False)
    out = [f"Testes funcionais pela API ({args.url}), {len(df)} fotos", ""]
    for caso, s in df.groupby("caso", sort=False):
        ok = s[s.status == 200]
        out.append(f"[{caso}] {len(s)} fotos | recusadas (422): {(s.status == 422).sum()} | com peso: {len(ok)}")
        if len(ok):
            out.append(f"   campos completos (peso, faixa, margem, imagens): {int(ok.campos_ok.sum())} de {len(ok)} | "
                       f"aviso de espécie: {int((~ok.bovino_confirmado.astype(bool)).sum())} | aviso de faixa: {int(ok.aviso_faixa.sum())}")
        if "peso_avaliacao" in s and s.peso_avaliacao.notna().any():
            d = (ok.peso_kg - ok.peso_avaliacao).abs()
            out.append(f"   diferença para a avaliação: máx {d.max():.2f} kg, mediana {d.median():.2f} kg")
        for r in s.itertuples():
            if caso != "valida":
                out.append(f"     {r.foto[:60]:60s} {r.origem[:45]:45s} status {r.status} peso {r.peso_kg} "
                           f"espécie_ok {r.bovino_confirmado} aviso_faixa {r.aviso_faixa}")
    out.append(f"\nFotos do teste final com 2 ou mais instâncias de animal: {len(varios)} de {len(teste)}")
    open(os.path.join(SAIDA, "resumo.txt"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
