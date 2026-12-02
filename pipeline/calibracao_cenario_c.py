"""Calibração da ResNet18-YOLO no cenário C (números da Seção VII-D e da Tabela VIII). Só lê predições salvas.

Entradas: resultados/pendencias/dev_yolo.csv (desenvolvimento, fora da dobra) e
resultados/pendencias/teste_cenario_c.csv (teste final, 1.103 fotos com detecção).
Saída: resultados/pendencias/calibracao_cenario_c.json

- viés e MAPE por faixa de peso real e de peso estimado;
- inclinação da regressão do peso real sobre o estimado (teste final);
- "esticar": desfaz a compressão medida no desenvolvimento (estimado = a + b * real => real = (estimado - a) / b);
- recalibração linear ajustada no desenvolvimento (real = a + b * estimado).

Uso: python pipeline/calibracao_cenario_c.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caminhos import RAIZ  # noqa: E402

PEND = os.path.join(RAIZ, "resultados", "pendencias")
FAIXAS = [(0, 100), (100, 150), (150, 200), (200, 250), (250, 300), (300, 430)]


def por_faixa(ref, y, p):
    out = {}
    for lo, hi in FAIXAS:
        s = (ref >= lo) & (ref < hi)
        if s.sum():
            e = np.abs(p[s] - y[s])
            out[f"{lo}-{hi}"] = dict(n=int(s.sum()), vies=float((p[s] - y[s]).mean()), mae=float(e.mean()),
                                     mape=float((e / y[s]).mean() * 100))
    return out


def main():
    dev = pd.read_csv(os.path.join(PEND, "dev_yolo.csv"))
    te = pd.read_csv(os.path.join(PEND, "teste_cenario_c.csv"))
    yd, pd_ = dev.peso_real.to_numpy(float), dev.pred_resnet18_yolo.to_numpy(float)
    y, p = te.peso_real.to_numpy(float), te.pred_resnet18_yolo.to_numpy(float)
    inclinacao = float(np.polyfit(p, y, 1)[0])
    b_c, a_c = np.polyfit(yd, pd_, 1)
    esticado = (p - a_c) / b_c
    b_r, a_r = np.polyfit(pd_, yd, 1)
    recal = a_r + b_r * p
    R = dict(
        mae=float(np.abs(p - y).mean()),
        inclinacao_real_sobre_estimado=inclinacao,
        esticar=dict(a=float(a_c), b=float(b_c), mae=float(np.abs(esticado - y).mean()),
                     vies_por_faixa_real=por_faixa(y, y, esticado)),
        recalibracao=dict(a=float(a_r), b=float(b_r), mae=float(np.abs(recal - y).mean())),
        por_faixa_real=por_faixa(y, y, p),
        por_faixa_estimada=por_faixa(p, y, p),
    )
    with open(os.path.join(PEND, "calibracao_cenario_c.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1)
    print(f"MAE {R['mae']:.2f} | inclinação {inclinacao:.2f} | esticar {R['esticar']['mae']:.2f} | "
          f"recalibração {R['recalibracao']['mae']:.2f}")
    for k, v in R["por_faixa_real"].items():
        print(f"  real {k}: n {v['n']}, viés {v['vies']:+.1f}, MAE {v['mae']:.1f}, MAPE {v['mape']:.1f}%")


if __name__ == "__main__":
    main()
