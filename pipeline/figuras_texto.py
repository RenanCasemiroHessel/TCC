"""Figuras do texto geradas a partir das predições e estatísticas salvas (nada é treinado).

  diferencas_cenarios  aumento do MAE entre os cenários A, B', B e C, com IC 95% (resultados/estatisticas/e2_e3.json)
  dispersao_r18yolo    peso estimado x peso real da ResNet18-YOLO no cenário C, com a faixa de 90 a 248 kg em que
                       o protótipo não avisa (modelos/modelos_r18_yolo/uso_real.csv)
Saídas em resultados/figuras/ (.pdf e .png). Rode antes estatisticas_e2_e3.py.
Uso: python pipeline/figuras_texto.py
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caminhos import MODELOS, RESULTADOS  # noqa: E402

SAIDA = os.path.join(RESULTADOS, "figuras")
FAIXA = (90.0, 248.0)  # FAIXA_CONFIAVEL_KG do app/app.py
TINTA, SUAVE, GRADE = "#222222", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 8.5, "text.color": TINTA,
                     "axes.labelcolor": TINTA, "xtick.color": SUAVE, "ytick.color": SUAVE})


def kg(x, sinal=True):
    return (f"{x:+.2f}" if sinal else f"{x:.2f}").replace(".", ",").replace("-", "−")


def salvar(fig, nome):
    os.makedirs(SAIDA, exist_ok=True)
    for ext in ("pdf", "png"):
        meta = {"CreationDate": None} if ext == "pdf" else {}  # sem data: o PDF não muda a cada execução
        fig.savefig(os.path.join(SAIDA, f"{nome}.{ext}"), dpi=300, metadata=meta)
    plt.close(fig)


def diferencas_cenarios(S):
    passos = [("medidas", "A → B'\nsó as medidas do marcador"),
              ("visibilidade", "B' → B\nsó o marcador visível"),
              ("H2", "B → C\nmáscara do YOLO11")]
    modelos = {"ResNet18-Ref": ("app_r18", "#1f5fbf", "o", 0.14), "EffNetV2-384": ("app_ef", "#d9622b", "D", -0.14)}
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    ax.axvline(0, color=SUAVE, lw=0.8)
    for i, (chave, _) in enumerate(passos):
        y0 = len(passos) - 1 - i
        for nome, (bloco, cor, marca, desloc) in modelos.items():
            v = S[bloco][chave]
            y = y0 + desloc
            ax.plot(v["ic"], [y, y], color=cor, lw=1.6, solid_capstyle="butt")
            ax.plot(v["dif"], y, marker=marca, color=cor, ms=4.5, ls="none")
            ax.annotate(kg(v["dif"]), (v["ic"][1], y), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=7, color=TINTA)
    ax.set_yticks(range(len(passos)))
    ax.set_yticklabels([r for _, r in reversed(passos)], fontsize=7.2, color=TINTA)
    ax.set_ylim(-0.55, len(passos) - 0.45)
    ax.set_xlim(-0.6, 4.6)
    ax.set_xlabel("Aumento do MAE (kg), com IC 95%")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(SUAVE)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRADE, lw=0.6)
    ax.set_axisbelow(True)
    alcas = [Line2D([], [], marker=m, color=c, lw=1.6, ms=4.5) for _, c, m, _ in modelos.values()]
    ax.legend(alcas, list(modelos), loc="lower right", fontsize=7, frameon=False, handletextpad=0.4)
    fig.tight_layout(pad=0.3)
    salvar(fig, "diferencas_cenarios")


def dispersao_r18yolo():
    div = pd.read_csv(os.path.join(RESULTADOS, "divisoes", "divisoes_por_imagem.csv"))
    teste = div[div.conjunto == "teste_final"][["key", "vista"]]
    u = pd.read_csv(os.path.join(MODELOS, "modelos_r18_yolo", "uso_real.csv")).merge(teste, on=["key", "vista"])
    u = u.dropna(subset=["novo_yolo"])
    y, p = u.peso_real.to_numpy(), u.novo_yolo.to_numpy()
    dentro = (p >= FAIXA[0]) & (p < FAIXA[1])
    lim = (20, 440)
    fig, ax = plt.subplots(figsize=(3.45, 3.1))
    ax.axhspan(*FAIXA, color="#1f5fbf", alpha=0.07, lw=0)
    for v in FAIXA:
        ax.axhline(v, color="#1f5fbf", lw=0.6, ls=(0, (3, 2)))
    ax.plot(lim, lim, color=SUAVE, lw=0.8)
    ax.scatter(y, p, s=5, color="#1f5fbf", alpha=0.45, lw=0)
    ax.text(lim[1] - 6, FAIXA[1] + 6, f"estimativa sem aviso: {FAIXA[0]:.0f} a {FAIXA[1]:.0f} kg",
            ha="right", va="bottom", fontsize=6.8, color="#1f5fbf")
    ax.text(lim[1] - 6, lim[1] - 18, "y = x", ha="right", fontsize=6.8, color=SUAVE)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Peso real (kg)")
    ax.set_ylabel("Peso estimado (kg)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(SUAVE)
    ax.grid(color=GRADE, lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.3)
    salvar(fig, "dispersao_r18yolo")
    info = dict(n=int(len(u)), dentro_da_faixa=int(dentro.sum()), acima=int((p >= FAIXA[1]).sum()),
                abaixo=int((p < FAIXA[0]).sum()), maior_estimativa=float(p.max()), menor_estimativa=float(p.min()),
                mae_dentro=float(np.abs(p - y)[dentro].mean()), mae_fora=float(np.abs(p - y)[~dentro].mean()))
    print("dispersão:", info)
    return info


def main():
    with open(os.path.join(RESULTADOS, "estatisticas", "e2_e3.json")) as f:
        S = json.load(f)
    diferencas_cenarios(S)
    info = dispersao_r18yolo()
    with open(os.path.join(SAIDA, "dispersao_r18yolo.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"figuras em {SAIDA}")


if __name__ == "__main__":
    main()
