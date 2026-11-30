"""Números de E2 e E3 do texto, com uma regra única de avaliação, a partir das predições salvas.

Modelos treinados sem as fotos idênticas; teste final sem elas (1.107 fotos, 1.103 com detecção no cenário C):
ResNet18-Ref (3 modelos), EffNetV2-384 (5 modelos), ResNet18-YOLO e os dois controles.
Regra única: IC 95% por bootstrap dos animais com 2.000 reamostragens (semente 0); média das duas vistas
aritmética, em kg; Wilcoxon sobre o erro médio de cada animal.

Seções (e onde aparecem no texto):
  1. teste final pelo script de treino, máscara de referência ............ Tabela de E2 e cenário A
  2. conjunto do caminho do aplicativo e segmentação (IoU, Dice, rejeição) . Tabela de segmentação
  3. cenários A, B', B e C da ResNet18-Ref e da EffNetV2-384 .............. Fig. dos cenários, H2
  4. todos os modelos no cenário C, vistas e recortes ...................... Tabela de E3, E2 no cenário C
  5. comparações pareadas da ResNet18-YOLO com os controles ................ texto de E3
  6. faixas de peso e extrapolação ......................................... Tabela de faixas
  7. sementes de treino (se os treinos de treinar_sementes_e_ablacao.sh existirem) ....... variação entre sementes
  8. ResNet18-Ref com 5 dobras, Ridge e XGBoost no cenário C, YOLO no desenvolvimento
Grava resultados/estatisticas/e2_e3.json e imprime um resumo. Nada é treinado.
Uso: python pipeline/estatisticas_e2_e3.py
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caminhos import RAIZ  # noqa: E402

os.chdir(RAIZ)
OUT = os.path.join(RAIZ, "resultados", "estatisticas")
R18, EF = "modelos/modelos_r18_ref_sem_dup", "modelos/modelos_ef384_sem_dup"
CAM = "resultados/caminho_app/teste_final_caminho_real_sem_dup.csv"
EXT = "resultados/caminho_app/extrapolacao_acima_430kg_sem_dup.csv"
TAB_C = "resultados/caminho_app/tabulares_cenario_c_teste.csv"
YOLO_DEV = "resultados/caminho_app/yolo_desenvolvimento.csv"
B = 2000
# cenários dos modelos treinados com máscara de referência (colunas de CAM)
CENARIOS = {"A": "manual_sticker", "B'": "manual_apagado", "B": "manual_sem_sticker", "C": "yolo"}
# ResNet18-YOLO e controles: pasta da semente 42 (a do texto) e prefixo das outras sementes em modelos/sementes/
FAMILIAS = {
    "r18yolo": ("modelos/modelos_r18_yolo", "r18_yolo"),
    "mask": ("modelos/modelos_r1_ref_igual_yolo", "ctrl_mascara"),
    "arch": ("modelos/modelos_r3_efnet_igual_yolo", "ctrl_arq"),
}


def met(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = np.abs(y - p)
    pc = e / y * 100
    return dict(
        n=int(len(y)),
        mae=float(e.mean()),
        mape=float(pc.mean()),
        r2=float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        a10=float((pc <= 10).mean() * 100),
        a15=float((pc <= 15).mean() * 100),
        a20=float((pc <= 20).mean() * 100),
        p80=float(np.percentile(e, 80)),
    )


def boot(d, chaves, seed=0):
    """IC 95% da média de d, reamostrando animais com todas as suas fotos."""
    g = pd.DataFrame({"k": np.asarray(chaves), "d": np.asarray(d, float)}).groupby("k")["d"].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(g), (B, len(g)))
    return [float(x) for x in np.percentile(s[idx].sum(1) / c[idx].sum(1), [2.5, 97.5])]


def ic_mae(y, p, chaves):
    return boot(np.abs(np.asarray(y, float) - np.asarray(p, float)), chaves)


def par(ea, eb, chaves):
    """Diferença pareada de MAE (A − B): média, IC por animais e Wilcoxon sobre o erro médio de cada animal."""
    ea, eb = np.asarray(ea, float), np.asarray(eb, float)
    por_animal = pd.DataFrame({"k": np.asarray(chaves), "d": ea - eb}).groupby("k")["d"].mean()
    return dict(dif=float((ea - eb).mean()), ic=boot(ea - eb, chaves), p=float(wilcoxon(por_animal.values).pvalue),
                n=int(len(por_animal)))


def holm(ps):
    o = np.argsort(ps)
    r, m = np.zeros(len(ps)), 0.0
    for k, i in enumerate(o):
        m = max(m, (len(ps) - k) * ps[i])
        r[i] = min(1.0, m)
    return r.tolist()


def e2(d):
    """Lateral, traseira e média das duas nos animais com as duas vistas; Holm nas três comparações."""
    w = d.pivot_table(index="key", columns="vista", values="peso_pred").dropna()
    y = d.groupby("key").peso_real.first().reindex(w.index).to_numpy()
    g = w.index.to_numpy()
    pred = {"lateral": w.side.to_numpy(), "traseira": w.rear.to_numpy(), "media": ((w.side + w.rear) / 2).to_numpy()}
    o = {k: met(y, v) | {"ic": ic_mae(y, v, g)} for k, v in pred.items()}
    err = {k: np.abs(y - v) for k, v in pred.items()}
    pares = {
        "lateral-traseira": par(err["lateral"], err["traseira"], g),
        "media-lateral": par(err["media"], err["lateral"], g),
        "media-traseira": par(err["media"], err["traseira"], g),
    }
    for k, h in zip(pares, holm([v["p"] for v in pares.values()])):
        pares[k]["p_holm"] = h
    o["pares"] = pares
    o["animais"] = int(len(w))
    return o


def uso_real(pasta):
    """Predições no caminho do aplicativo (avaliar_uso_real.py), uma linha por foto."""
    return pd.read_csv(f"{pasta}/uso_real.csv")[["key", "vista", "novo_yolo"]]


S = {}

# 1. teste final pelo script de treino (máscara de referência, medidas do marcador quando houver)
for nm, pasta in (("r18", R18), ("ef", EF)):
    h = pd.read_csv(f"{pasta}/predicoes_holdout.csv")
    o = pd.read_csv(f"{pasta}/predicoes_oof.csv")
    S[f"final_{nm}"] = met(h.peso_real, h.peso_pred) | {
        "ic": ic_mae(h.peso_real, h.peso_pred, h.key),
        "animais": int(h.key.nunique()),
        "B4": met(h[h.lote == "B4"].peso_real, h[h.lote == "B4"].peso_pred),
    }
    S[f"oof_{nm}"] = met(o.peso_real, o.peso_pred) | {"animais": int(o.key.nunique())}
    S[f"e2_{nm}"] = {"dev": e2(o), "teste": e2(h)}

# 2. conjunto de avaliação do caminho do aplicativo e segmentação
div = pd.read_csv("resultados/divisoes/divisoes_por_imagem.csv")
lista_teste = div[div.conjunto == "teste_final"][["key", "vista"]]
c = pd.read_csv(CAM).merge(lista_teste, on=["key", "vista"], how="inner")  # 1.107 fotos, sem as idênticas
for nm, (pasta, _) in FAMILIAS.items():
    c = c.merge(uso_real(pasta).rename(columns={"novo_yolo": f"{nm}_yolo"}), on=["key", "vista"], how="left")
teste = c
S["teste_fotos"], S["teste_animais"] = int(len(teste)), int(teste.key.nunique())
so_vaca, cinco = teste.yolo_so_vaca.astype(bool), teste.yolo_detectou.astype(bool)
S["so_vaca_falhas"] = int((~so_vaca).sum())
S["so_vaca_falhas_traseira"] = int(((~so_vaca) & (teste.vista == "rear")).sum())
S["cinco_falhas"] = int((~cinco).sum())
det = teste[cinco].reset_index(drop=True)
MOD = {"r18yolo": "r18yolo_yolo", "mask": "mask_yolo", "arch": "arch_yolo", "r18": "r18_yolo", "ef": "ef_yolo"}
assert det[list(MOD.values())].notna().all().all(), det[list(MOD.values())].isna().sum()
y, g = det.peso_real.to_numpy(), det.key.to_numpy()
S["n_det"], S["animais_det"] = int(len(det)), int(det.key.nunique())
seg = {"Todas": np.ones(len(det), bool)}
for lote, nome, vista in (("B2", "lateral", "side"), ("B2", "traseira", "rear"), ("B3", "lateral", "side"),
                          ("B4", "lateral", "side"), ("B4", "traseira", "rear")):
    seg[f"{lote}, {nome}"] = ((det.lote == lote) & (det.vista == vista)).to_numpy()
S["yolo"] = {k: dict(n=int(m.sum()), iou=float(det.iou[m].mean()), dice=float(det.dice[m].mean())) for k, m in seg.items()}
S["iou_abaixo_08"] = int((det.iou < 0.8).sum())

# 3. modelos treinados com máscara de referência: cenários A, B', B e C nas mesmas 1.103 fotos
tem_b_linha = "r18_manual_apagado" in det.columns
cen = {k: v for k, v in CENARIOS.items() if tem_b_linha or k != "B'"}
for nm in ("r18", "ef"):
    o = {}
    recortes = (("todos", np.ones(len(det), bool)), ("lt250", y < 250), ("lt250_sB3", (y < 250) & (det.lote.to_numpy() != "B3")))
    for rn, mk in recortes:
        s = det[mk]
        o[rn] = {k: met(s.peso_real, s[f"{nm}_{k}"]) | {"ic": ic_mae(s.peso_real, s[f"{nm}_{k}"], s.key)} for k in cen.values()}
    e = {k: np.abs(y - det[f"{nm}_{v}"].to_numpy()) for k, v in cen.items()}
    o["H2"] = par(e["C"], e["B"], g)  # B -> C: só a máscara muda
    o["marcador"] = par(e["B"], e["A"], g)  # A -> B: medidas e visibilidade do marcador
    if tem_b_linha:
        o["medidas"] = par(e["B'"], e["A"], g)  # A -> B': só as medidas do marcador (marcador apagado nos dois)
        o["visibilidade"] = par(e["B"], e["B'"], g)  # B' -> B: só o marcador volta a aparecer na foto
        o["mascara_apagado"] = par(e["C"], e["B'"], g)  # B' -> C
    S[f"app_{nm}"] = o
S["app_r18_vs_ef"] = {k: par(np.abs(y - det[f"r18_{k}"]), np.abs(y - det[f"ef_{k}"]), g) for k in ("manual_sticker", "yolo")}

# 4. todos os modelos no cenário C (condições do protótipo)
S["usoreal"] = {}
for nm, col in MOD.items():
    p = det[col].to_numpy()
    o = met(y, p) | {"ic": ic_mae(y, p, g)}
    for rn, mk in (("lt250", y < 250), ("lt250_sB3", (y < 250) & (det.lote.to_numpy() != "B3")), ("100_250", (y >= 100) & (y < 250))):
        o[rn] = met(y[mk], p[mk])
    o["vistas"] = e2(det.assign(peso_pred=p))
    rec = {}
    grupos = [("Fêmeas", det.sexo_M == 0), ("Machos", det.sexo_M == 1)] + [(f"Lote {lote}", det.lote == lote) for lote in ("B2", "B3", "B4")]
    grupos += [(f"{a}-{b}", (y >= a) & (y < b)) for a, b in ((0, 100), (100, 150), (150, 200), (200, 250), (250, 300), (300, 430))]
    for lab, mk in grupos:
        mk = np.asarray(mk)
        m = met(y[mk], p[mk])
        rec[lab] = [int(mk.sum()), round(m["mae"], 1), round(m["a10"], 1)]
    o["recortes"] = rec
    S["usoreal"][nm] = o

# 5. comparações pareadas da ResNet18-YOLO e dos controles no cenário C
S["cmp"] = {}
for a, b in (("r18yolo", "r18"), ("r18yolo", "ef"), ("mask", "r18yolo"), ("mask", "r18"), ("arch", "r18yolo"), ("arch", "ef")):
    S["cmp"][f"{a}-{b}"] = par(np.abs(y - det[MOD[a]]), np.abs(y - det[MOD[b]]), g) | {"n": int(len(det))}

# 6. faixas de peso e extrapolação (EffNetV2-384, teste + desenvolvimento)
t = pd.concat([pd.read_csv(f"{EF}/predicoes_holdout.csv"), pd.read_csv(f"{EF}/predicoes_oof.csv")])
S["faixas_ef"] = []
for a, b in [(36, 100), (100, 150), (150, 200), (200, 250), (250, 300), (300, 350), (350, 430)]:
    mk = (t.peso_real >= a) & (t.peso_real < b)
    S["faixas_ef"].append(dict(faixa=f"{a}-{b}", n=int(mk.sum()), real=float(t.peso_real[mk].mean()),
                               pred=float(t.peso_pred[mk].mean()), vies=float((t.peso_pred - t.peso_real)[mk].mean())))
S["maior_pred_ef"] = float(t.peso_pred.max())
ex = pd.read_csv(EXT)
S["extrap"] = dict(ef=[float(ex.ef_yolo.min()), float(ex.ef_yolo.max())], r18=[float(ex.r18_yolo.min()), float(ex.r18_yolo.max())])

# 6b. marcador apagado no cenário C: predições do script de treino no cache do YOLO11 (marcador apagado)
apag = {}
for nm, (pasta, _) in FAMILIAS.items():
    h = pd.read_csv(f"{pasta}/predicoes_holdout.csv").merge(lista_teste, on=["key", "vista"])
    apag[nm] = h.set_index(["key", "vista"])["peso_pred"]
    S.setdefault("apagado_c", {})[nm] = met(h.peso_real, h.peso_pred) | {"ic": ic_mae(h.peso_real, h.peso_pred, h.key)}
ha = pd.read_csv(f"{FAMILIAS['r18yolo'][0]}/predicoes_holdout.csv").merge(lista_teste, on=["key", "vista"])
ha = ha.assign(arch=apag["arch"].reindex(pd.MultiIndex.from_frame(ha[["key", "vista"]])).to_numpy())
S["apagado_c"]["arch-r18yolo"] = par(np.abs(ha.arch - ha.peso_real), np.abs(ha.peso_pred - ha.peso_real), ha.key)

# 7. sementes de treino: MAE no cenário C (mesmas 1.103 fotos) de cada semente e do conjunto das sementes
S["sementes"] = {}
for nm, (pasta42, prefixo) in FAMILIAS.items():
    pastas = {42: pasta42} | {int(p.rsplit("_s", 1)[1]): p for p in sorted(glob.glob(f"modelos/sementes/{prefixo}_s*"))
                              if os.path.exists(f"{p}/uso_real.csv")}
    if len(pastas) < 2:
        continue
    preds = {}
    for s_, pasta in pastas.items():
        u = det[["key", "vista"]].merge(uso_real(pasta), on=["key", "vista"], how="left")
        assert u.novo_yolo.notna().all(), pasta
        preds[s_] = u.novo_yolo.to_numpy()
    maes = {s_: float(np.abs(p - y).mean()) for s_, p in preds.items()}
    media_sementes = np.mean(list(preds.values()), axis=0)
    S["sementes"][nm] = dict(mae_por_semente=maes, media=float(np.mean(list(maes.values()))),
                             dp=float(np.std(list(maes.values()), ddof=1)), minimo=min(maes.values()), maximo=max(maes.values()),
                             conjunto_das_sementes=met(y, media_sementes) | {"ic": ic_mae(y, media_sementes, g)})
if "r18yolo" in S["sementes"]:
    base = S["sementes"]["r18yolo"]["mae_por_semente"]
    for nm in ("mask", "arch"):
        if nm in S["sementes"]:
            outra = S["sementes"][nm]["mae_por_semente"]
            comuns = sorted(set(base) & set(outra))
            difs = [outra[s_] - base[s_] for s_ in comuns]
            S["sementes"][f"{nm}-r18yolo"] = dict(sementes=comuns, dif_por_semente=difs, media=float(np.mean(difs)),
                                                  dp=float(np.std(difs, ddof=1)) if len(difs) > 1 else None)

# 8a. ResNet18-Ref com 5 dobras: teste final pelo script de treino e cenário C, por semente
ref5 = {}
for pasta in sorted(glob.glob("modelos/sementes/r18_ref_5dobras_s*")):
    if not (os.path.exists(f"{pasta}/predicoes_holdout.csv") and os.path.exists(f"{pasta}/uso_real.csv")):
        continue
    h = pd.read_csv(f"{pasta}/predicoes_holdout.csv").merge(lista_teste, on=["key", "vista"])
    u = det[["key", "vista"]].merge(uso_real(pasta), on=["key", "vista"], how="left")
    ref5[int(pasta.rsplit("_s", 1)[1])] = dict(final=met(h.peso_real, h.peso_pred), cenario_c=met(y, u.novo_yolo))
if ref5:
    S["ref5"] = dict(por_semente=ref5,
                     final_media=float(np.mean([v["final"]["mae"] for v in ref5.values()])),
                     final_dp=float(np.std([v["final"]["mae"] for v in ref5.values()], ddof=1)) if len(ref5) > 1 else None,
                     c_media=float(np.mean([v["cenario_c"]["mae"] for v in ref5.values()])),
                     c_dp=float(np.std([v["cenario_c"]["mae"] for v in ref5.values()], ddof=1)) if len(ref5) > 1 else None)
    # comparações pareadas no cenário C com a semente 42 da Ref de 5 dobras (parágrafo "Número de dobras")
    if 42 in ref5:
        p5 = det[["key", "vista"]].merge(uso_real("modelos/sementes/r18_ref_5dobras_s42"), on=["key", "vista"], how="left")
        e5 = np.abs(y - p5.novo_yolo.to_numpy())
        S["ref5"]["cmp"] = {"ref5-r18": par(e5, np.abs(y - det[MOD["r18"]]), g),
                            "r18yolo-ref5": par(np.abs(y - det[MOD["r18yolo"]]), e5, g),
                            "mask-ref5": par(np.abs(y - det[MOD["mask"]]), e5, g)}

# 8b. Ridge e XGBoost no cenário C (tabulares_cenario_c.py), contra a ResNet18-YOLO nas mesmas fotos
if os.path.exists(TAB_C):
    tc = det[["key", "vista"]].merge(pd.read_csv(TAB_C), on=["key", "vista"], how="left")
    assert tc[["ridge", "xgboost"]].notna().all().all()
    S["tabulares_c"] = {}
    for nm in ("ridge", "xgboost"):
        p = tc[nm].to_numpy()
        S["tabulares_c"][nm] = met(y, p) | {"ic": ic_mae(y, p, g), "menos_r18yolo": par(np.abs(y - p), np.abs(y - det.r18yolo_yolo), g)}

# 8c. YOLO11 no desenvolvimento: rejeição só com cow e com as 5 classes
if os.path.exists(YOLO_DEV):
    yd = pd.read_csv(YOLO_DEV)
    S["yolo_dev"] = dict(n=int(len(yd)), so_vaca_falhas=int((~yd.so_vaca).sum()), cinco_falhas=int((~yd.cinco_classes).sum()),
                         so_vaca_falhas_traseira=int(((~yd.so_vaca) & (yd.vista == "rear")).sum()),
                         traseiras=int((yd.vista == "rear").sum()))

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "e2_e3.json"), "w") as f:
    json.dump(S, f, indent=1, ensure_ascii=False, default=float)


# resumo
def ci(v):
    return f"({v['ic'][0]:.2f}-{v['ic'][1]:.2f})"


def dd(v):
    return f"{v['dif']:+.2f} [{v['ic'][0]:+.2f},{v['ic'][1]:+.2f}] p {v['p']:.3g}"


print(f"teste: {S['teste_fotos']} fotos, {S['teste_animais']} animais | det {S['n_det']} ({S['animais_det']} animais) | "
      f"so vaca falha {S['so_vaca_falhas']} (traseira {S['so_vaca_falhas_traseira']}) | 5 classes falha {S['cinco_falhas']} | "
      f"iou<0.8 {S['iou_abaixo_08']}")
print("yolo", {k: (v["n"], round(v["iou"], 3), round(v["dice"], 3)) for k, v in S["yolo"].items()})
for nm in ("r18", "ef"):
    F, O = S[f"final_{nm}"], S[f"oof_{nm}"]
    print(f"[{nm}] final ref: n={F['n']} ({F['animais']} an) MAE {F['mae']:.2f} {ci(F)} MAPE {F['mape']:.1f} R2 {F['r2']:.3f} "
          f"a10 {F['a10']:.1f} | B4 {F['B4']['mae']:.2f} | OOF {O['mae']:.2f} ({O['n']} fotos, {O['animais']} an)")
    for t_ in ("dev", "teste"):
        o = S[f"e2_{nm}"][t_]
        print(f"   E2 {t_} ({o['animais']} an): " + " | ".join(
            f"{k} {o[k]['mae']:.2f} {ci(o[k])} MAPE {o[k]['mape']:.1f} R2 {o[k]['r2']:.3f} a10 {o[k]['a10']:.1f}" for k in ("lateral", "traseira", "media")))
        print("      " + " | ".join(f"{k} {v['dif']:+.2f} [{v['ic'][0]:+.2f},{v['ic'][1]:+.2f}] p {v['p']:.3f} pH {v['p_holm']:.3f}" for k, v in o["pares"].items()))
    A = S[f"app_{nm}"]
    for rn in ("todos", "lt250", "lt250_sB3"):
        print(f"   app {rn}: " + " | ".join(
            f"{k} n{v['n']} {v['mae']:.2f} {ci(v)} MAPE {v['mape']:.1f} R2 {v['r2']:.3f} a10 {v['a10']:.1f} p80 {v['p80']:.1f}" for k, v in A[rn].items()))
    for k in ("H2", "marcador", "medidas", "visibilidade", "mascara_apagado"):
        if k in A:
            print(f"   {k}: {dd(A[k])}")
for k, v in S["app_r18_vs_ef"].items():
    print(f"r18-ef {k}: {dd(v)}")
for nm, o in S["usoreal"].items():
    v = o["vistas"]
    L, T, M, P = v["lateral"], v["traseira"], v["media"], v["pares"]
    print(f"[uso {nm}] MAE {o['mae']:.2f} {ci(o)} MAPE {o['mape']:.1f} R2 {o['r2']:.3f} a10 {o['a10']:.1f} a20 {o['a20']:.1f} "
          f"p80 {o['p80']:.1f} | <250 n{o['lt250']['n']} {o['lt250']['mae']:.2f} | <250 sB3 n{o['lt250_sB3']['n']} "
          f"{o['lt250_sB3']['mae']:.2f} a10 {o['lt250_sB3']['a10']:.1f} | 100-250 n{o['100_250']['n']} a10 {o['100_250']['a10']:.1f} "
          f"a15 {o['100_250']['a15']:.1f} a20 {o['100_250']['a20']:.1f}")
    print(f"   vistas ({v['animais']} an): lat {L['mae']:.2f} a10 {L['a10']:.1f} | tras {T['mae']:.2f} a10 {T['a10']:.1f} | "
          f"media {M['mae']:.2f} a10 {M['a10']:.1f} | " + " | ".join(f"{k} {dd(x)}" for k, x in P.items()))
    print("   recortes", o["recortes"])
for k, v in S["cmp"].items():
    print(f"cmp {k}: {dd(v)} n {v['n']}")
print("faixas ef", [(x["faixa"], x["n"], round(x["vies"], 1)) for x in S["faixas_ef"]], "maior", round(S["maior_pred_ef"]), "extrap", S["extrap"])
for k, v in S["sementes"].items():
    print(f"sementes {k}: {json.dumps(v, default=float)}")
for k, v in S["apagado_c"].items():
    print(f"apagado C {k}: " + (dd(v) if "dif" in v else f"MAE {v['mae']:.2f} {ci(v)} n {v['n']}"))
if "ref5" in S:
    print(f"ref5: final {S['ref5']['final_media']:.2f} ± {S['ref5']['final_dp']} | C {S['ref5']['c_media']:.2f} ± {S['ref5']['c_dp']} "
          f"| {[(s_, round(v['final']['mae'], 2), round(v['cenario_c']['mae'], 2)) for s_, v in S['ref5']['por_semente'].items()]}")
    for k, v in S["ref5"].get("cmp", {}).items():
        print(f"ref5 cmp {k}: {v['dif']:+.2f} [{v['ic'][0]:+.2f},{v['ic'][1]:+.2f}] p {v['p']:.3g}")
for k, v in S.get("tabulares_c", {}).items():
    print(f"tabular C {k}: MAE {v['mae']:.2f} {ci(v)} R2 {v['r2']:.3f} a10 {v['a10']:.1f} | − r18yolo {dd(v['menos_r18yolo'])}")
if "yolo_dev" in S:
    print("yolo dev", S["yolo_dev"])
