"""Números de E2 e E3 do texto, com uma regra única de avaliação, a partir das predições salvas.

Modelos treinados sem as fotos idênticas e teste final sem elas (1.103 imagens com detecção no cenário C):
ResNet18-Ref (3 modelos), EffNetV2-384 (5 modelos), ResNet18-YOLO e os dois controles.
  - E2: lateral, traseira e média das duas, com IC por bootstrap dos animais e Wilcoxon corrigido por Holm
    (família: as três comparações entre configurações de vistas, separadamente por modelo e conjunto)
  - E3: segmentação (IoU, Dice, rejeição), cenários A, B e C, H2 e comparações da ResNet18-YOLO com os controles
    (valores-p do Wilcoxon sem correção de Holm, como no texto)
Grava resultados/estatisticas/e2_e3.json e imprime um resumo. Nada é treinado.
Uso: python pipeline/estatisticas_e2_e3.py
"""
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
os.makedirs(OUT, exist_ok=True)
MODO = "novo"
R18, EF = "modelos/modelos_r18_ref_sem_dup", "modelos/modelos_ef384_sem_dup"
CAM = "resultados/caminho_app/teste_final_caminho_real_sem_dup.csv"
EXT = "resultados/caminho_app/extrapolacao_acima_430kg_sem_dup.csv"
rng = np.random.default_rng(0)
S = {}
def met(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float); e = np.abs(y - p); pc = e / y * 100
    return dict(n=int(len(y)), mae=float(e.mean()), mape=float(pc.mean()), r2=float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                a10=float((pc <= 10).mean() * 100), a15=float((pc <= 15).mean() * 100), a20=float((pc <= 20).mean() * 100), p80=float(np.percentile(e, 80)))
def ic_mae(y, p, g, B=4000):
    e = np.abs(np.asarray(y) - np.asarray(p)); u, inv = np.unique(g, return_inverse=True); s = np.bincount(inv, e); n = np.bincount(inv)
    b = [(lambda i: s[i].sum() / n[i].sum())(rng.integers(0, len(u), len(u))) for _ in range(B)]
    return [float(x) for x in np.percentile(b, [2.5, 97.5])]
def par(ea, eb, g, B=4000):
    d = pd.Series(np.asarray(ea) - np.asarray(eb)); u = d.groupby(np.asarray(g)); s, n = u.sum().values, u.size().values
    b = [(lambda i: s[i].sum() / n[i].sum())(rng.integers(0, len(s), len(s))) for _ in range(B)]
    return dict(dif=float(d.mean()), ic=[float(x) for x in np.percentile(b, [2.5, 97.5])], p=float(wilcoxon(u.mean().values).pvalue), n=int(len(s)))
def holm(ps):
    o = np.argsort(ps); r = np.zeros(len(ps)); m = 0
    for k, i in enumerate(o): m = max(m, (len(ps) - k) * ps[i]); r[i] = min(1, m)
    return r.tolist()
def e2(d, extra=False):
    w = d.pivot_table(index='key', columns='vista', values='peso_pred').dropna(); y = d.groupby('key').peso_real.first().reindex(w.index)
    pred = {'lateral': w.side.values, 'traseira': w.rear.values, 'media': ((w.side + w.rear) / 2).values}
    o = {k: met(y.values, v) | {'ic': ic_mae(y.values, v, w.index.values)} for k, v in pred.items()}
    err = {k: np.abs(y.values - v) for k, v in pred.items()}; g = w.index.values
    pares = {'lateral-traseira': par(err['lateral'], err['traseira'], g), 'media-lateral': par(err['media'], err['lateral'], g), 'media-traseira': par(err['media'], err['traseira'], g)}
    for k, h in zip(pares, holm([v['p'] for v in pares.values()])): pares[k]['p_holm'] = h
    o['pares'] = pares; o['animais'] = int(len(w)); return o
# 1. teste final pelo script de treino (máscara de referência)
for nm, pasta in (('r18', R18), ('ef', EF)):
    h = pd.read_csv(f'{pasta}/predicoes_holdout.csv'); o = pd.read_csv(f'{pasta}/predicoes_oof.csv')
    S[f'final_{nm}'] = met(h.peso_real, h.peso_pred) | {'ic': ic_mae(h.peso_real.values, h.peso_pred.values, h.key.values), 'animais': int(h.key.nunique()),
                                                        'B4': met(h[h.lote == 'B4'].peso_real, h[h.lote == 'B4'].peso_pred)}
    S[f'oof_{nm}'] = met(o.peso_real, o.peso_pred) | {'animais': int(o.key.nunique())}
    S[f'e2_{nm}'] = {'dev': e2(o), 'teste': e2(h)}
# 2. conjunto de avaliação do caminho do aplicativo
c = pd.read_csv(CAM)
u = pd.read_csv('modelos/modelos_r18_yolo/uso_real.csv')[['key', 'vista', 'duplicata', 'novo_yolo']].rename(columns={'novo_yolo': 'r18yolo_yolo'})
r1 = pd.read_csv('modelos/modelos_r1_ref_igual_yolo/uso_real.csv')[['key', 'vista', 'novo_yolo']].rename(columns={'novo_yolo': 'mask_yolo'})
r3 = pd.read_csv('modelos/modelos_r3_efnet_igual_yolo/uso_real.csv')[['key', 'vista', 'novo_yolo']].rename(columns={'novo_yolo': 'arch_yolo'})
c = c.merge(u, on=['key', 'vista'], how='left').merge(r1, on=['key', 'vista'], how='left').merge(r3, on=['key', 'vista'], how='left')
assert c.duplicata.notna().all()
teste = c[~c.duplicata.astype(bool)]
S['teste_fotos'], S['teste_animais'] = int(len(teste)), int(teste.key.nunique())
# segmentação
S['so_vaca_falhas'] = int((~teste.yolo_so_vaca.astype(bool)).sum()); S['so_vaca_falhas_traseira'] = int(((~teste.yolo_so_vaca.astype(bool)) & (teste.vista == 'rear')).sum())
S['cinco_falhas'] = int((~teste.yolo_detectou.astype(bool)).sum())
det = teste[teste.yolo_detectou.astype(bool)].reset_index(drop=True)
assert det[['r18yolo_yolo', 'mask_yolo', 'arch_yolo']].notna().all().all(), det[['r18yolo_yolo', 'mask_yolo', 'arch_yolo']].isna().sum()
y = det.peso_real.values; g = det.key.values
S['n_det'], S['animais_det'] = int(len(det)), int(det.key.nunique())
seg = {'Todas': np.ones(len(det), bool)} | {f'{l}, {v}': ((det.lote == l) & (det.vista == vv)).values for l, v, vv in (('B2', 'lateral', 'side'), ('B2', 'traseira', 'rear'), ('B3', 'lateral', 'side'), ('B4', 'lateral', 'side'), ('B4', 'traseira', 'rear'))}
S['yolo'] = {k: dict(n=int(m.sum()), iou=float(det.iou[m].mean()), dice=float(det.dice[m].mean())) for k, m in seg.items()}
S['iou_abaixo_08'] = int((det.iou < 0.8).sum())
# 3. modelos treinados com máscara de referência: três cenários
for nm in ('r18', 'ef'):
    o = {}
    for rn, mk in (('todos', np.ones(len(det), bool)), ('lt250', y < 250), ('lt250_sB3', (y < 250) & (det.lote.values != 'B3'))):
        s = det[mk]; o[rn] = {k: met(s.peso_real, s[f'{nm}_{k}']) | {'ic': ic_mae(s.peso_real.values, s[f'{nm}_{k}'].values, s.key.values)} for k in ('manual_sticker', 'manual_sem_sticker', 'yolo')}
    e = {k: np.abs(y - det[f'{nm}_{k}'].values) for k in ('manual_sticker', 'manual_sem_sticker', 'yolo')}
    o['H2'] = par(e['yolo'], e['manual_sem_sticker'], g); o['marcador'] = par(e['manual_sem_sticker'], e['manual_sticker'], g)
    S[f'app_{nm}'] = o
S['app_r18_vs_ef'] = {k: par(np.abs(y - det[f'r18_{k}'].values), np.abs(y - det[f'ef_{k}'].values), g) for k in ('manual_sticker', 'yolo')}
# 4. todos os modelos nas condições do aplicativo
MOD = {'r18yolo': 'r18yolo_yolo', 'mask': 'mask_yolo', 'arch': 'arch_yolo', 'r18': 'r18_yolo', 'ef': 'ef_yolo'}
S['usoreal'] = {}
for nm, col in MOD.items():
    o = met(y, det[col]) | {'ic': ic_mae(y, det[col].values, g)}
    for rn, mk in (('lt250', y < 250), ('lt250_sB3', (y < 250) & (det.lote.values != 'B3')), ('100_250', (y >= 100) & (y < 250))):
        o[rn] = met(y[mk], det[col].values[mk])
    o['vistas'] = e2(det.assign(peso_pred=det[col]))
    rec = {}
    for lab, mk in [('Fêmeas', det.sexo_M == 0), ('Machos', det.sexo_M == 1)] + [(f'Lote {l}', det.lote == l) for l in ('B2', 'B3', 'B4')] + \
                   [(f'{a}-{b}', (y >= a) & (y < b)) for a, b in ((0, 100), (100, 150), (150, 200), (200, 250), (250, 300), (300, 430))]:
        mk = np.asarray(mk); m = met(y[mk], det[col].values[mk]); rec[lab] = [int(mk.sum()), round(m['mae'], 1), round(m['a10'], 1)]
    o['recortes'] = rec
    S['usoreal'][nm] = o
# 5. comparações pareadas da ResNet18-YOLO e dos controles (B=2000, como no texto)
def boot2000(d, keys, seed=0):
    gg = pd.DataFrame({'k': keys, 'd': d}).groupby('k')['d'].agg(['sum', 'count']); s_ = gg['sum'].values; c_ = gg['count'].values
    idx = np.random.default_rng(seed).integers(0, len(gg), (2000, len(gg))); r = s_[idx].sum(1) / c_[idx].sum(1)
    return [float(x) for x in np.percentile(r, [2.5, 97.5])]
cmp = {}
for a, b in (('r18yolo', 'r18'), ('r18yolo', 'ef'), ('mask', 'r18yolo'), ('mask', 'r18'), ('arch', 'r18yolo'), ('arch', 'ef')):
    ea = np.abs(y - det[MOD[a]].values); eb = np.abs(y - det[MOD[b]].values); d = ea - eb
    pa = pd.DataFrame({'k': g, 'a': ea, 'b': eb}).groupby('k').mean()
    cmp[f'{a}-{b}'] = dict(dif=float(d.mean()), ic=boot2000(d, g), p=float(wilcoxon(pa.a, pa.b).pvalue), n=int(len(det)))
S['cmp'] = cmp
# 6. faixas e extrapolação (EfficientNetV2-S, teste + desenvolvimento)
t = pd.concat([pd.read_csv(f'{EF}/predicoes_holdout.csv'), pd.read_csv(f'{EF}/predicoes_oof.csv')])
S['faixas_ef'] = [dict(faixa=f'{a}-{b}', n=int(((t.peso_real >= a) & (t.peso_real < b)).sum()), real=float(t.peso_real[(t.peso_real >= a) & (t.peso_real < b)].mean()),
                       pred=float(t.peso_pred[(t.peso_real >= a) & (t.peso_real < b)].mean()), vies=float((t.peso_pred - t.peso_real)[(t.peso_real >= a) & (t.peso_real < b)].mean()))
                  for a, b in [(36, 100), (100, 150), (150, 200), (200, 250), (250, 300), (300, 350), (350, 430)]]
S['maior_pred_ef'] = float(t.peso_pred.max())
ex = pd.read_csv(EXT); S['extrap'] = dict(ef=[float(ex.ef_yolo.min()), float(ex.ef_yolo.max())], r18=[float(ex.r18_yolo.min()), float(ex.r18_yolo.max())])
json.dump(S, open(os.path.join(OUT, 'e2_e3.json'), 'w'), indent=1, ensure_ascii=False, default=float)
# resumo
f = lambda x: f"{x:.2f}"
ci = lambda v: f"({v['ic'][0]:.2f}-{v['ic'][1]:.2f})"
dd = lambda v: f"{v['dif']:+.2f} [{v['ic'][0]:+.2f},{v['ic'][1]:+.2f}] p {v['p']:.3g}"
print(f"teste: {S['teste_fotos']} fotos, {S['teste_animais']} animais | det {S['n_det']} ({S['animais_det']} animais) | so vaca falha {S['so_vaca_falhas']} (traseira {S['so_vaca_falhas_traseira']}) | 5 classes falha {S['cinco_falhas']} | iou<0.8 {S['iou_abaixo_08']}")
print('yolo', {k: (v['n'], round(v['iou'], 3), round(v['dice'], 3)) for k, v in S['yolo'].items()})
for nm in ('r18', 'ef'):
    F = S[f'final_{nm}']; O = S[f'oof_{nm}']
    print(f"[{nm}] final ref: n={F['n']} ({F['animais']} an) MAE {f(F['mae'])} {ci(F)} MAPE {F['mape']:.1f} R2 {F['r2']:.3f} a10 {F['a10']:.1f} | B4 {f(F['B4']['mae'])} | OOF {f(O['mae'])} ({O['n']} fotos, {O['animais']} an)")
    for t_ in ('dev', 'teste'):
        o = S[f'e2_{nm}'][t_]; print(f"   E2 {t_} ({o['animais']} an): " + ' | '.join(f"{k} {f(o[k]['mae'])} {ci(o[k])} MAPE {o[k]['mape']:.1f} R2 {o[k]['r2']:.3f} a10 {o[k]['a10']:.1f}" for k in ('lateral', 'traseira', 'media')))
        print('      ' + ' | '.join(f"{k} {v['dif']:+.2f} [{v['ic'][0]:+.2f},{v['ic'][1]:+.2f}] p {v['p']:.3f} pH {v['p_holm']:.3f}" for k, v in o['pares'].items()))
    A = S[f'app_{nm}']
    for rn in ('todos', 'lt250', 'lt250_sB3'):
        print(f"   app {rn}: " + ' | '.join(f"{k} n{v['n']} {f(v['mae'])} {ci(v)} MAPE {v['mape']:.1f} R2 {v['r2']:.3f} a10 {v['a10']:.1f} p80 {v['p80']:.1f}" for k, v in A[rn].items()))
    for k in ('H2', 'marcador'): print(f"   {k}: {dd(A[k])}")
for k, v in S['app_r18_vs_ef'].items(): print(f"r18-ef {k}: {dd(v)}")
for nm, o in S['usoreal'].items():
    v = o['vistas']; L, T, M = v['lateral'], v['traseira'], v['media']; P = v['pares']
    print(f"[uso {nm}] MAE {f(o['mae'])} {ci(o)} MAPE {o['mape']:.1f} R2 {o['r2']:.3f} a10 {o['a10']:.1f} a20 {o['a20']:.1f} p80 {o['p80']:.1f} | <250 n{o['lt250']['n']} {f(o['lt250']['mae'])} | <250 sB3 n{o['lt250_sB3']['n']} {f(o['lt250_sB3']['mae'])} a10 {o['lt250_sB3']['a10']:.1f} | 100-250 n{o['100_250']['n']} a10 {o['100_250']['a10']:.1f} a15 {o['100_250']['a15']:.1f} a20 {o['100_250']['a20']:.1f}")
    print(f"   vistas ({v['animais']} an): lat {f(L['mae'])} a10 {L['a10']:.1f} | tras {f(T['mae'])} a10 {T['a10']:.1f} | media {f(M['mae'])} a10 {M['a10']:.1f} | lat-tras {P['lateral-traseira']['dif']:+.2f} [{P['lateral-traseira']['ic'][0]:+.2f},{P['lateral-traseira']['ic'][1]:+.2f}] | media-lat {P['media-lateral']['dif']:+.2f} [{P['media-lateral']['ic'][0]:+.2f},{P['media-lateral']['ic'][1]:+.2f}] | media-tras {P['media-traseira']['dif']:+.2f} [{P['media-traseira']['ic'][0]:+.2f},{P['media-traseira']['ic'][1]:+.2f}]")
    print('   recortes', o['recortes'])
for k, v in S['cmp'].items(): print(f"cmp {k}: {dd(v)} n {v['n']}")
print('faixas ef', [(x['faixa'], x['n'], round(x['vies'], 1)) for x in S['faixas_ef']], 'maior', round(S['maior_pred_ef']), 'extrap', S['extrap'])
