"""Week 8 check: why the weekday-safe model's pooled p@1000 on the week-2-only label is 0.126.
Re-runs w07_action_playbook.ipynb code cells (no file writes) and writes ../outputs/w08_p1000_check.json.
Run from work/notebooks:  python ../scripts/w08_p1000_check.py .
Per-client caps are an exploratory, post-hoc check, not a pre-registered model choice."""
import json, sys, os, numpy as np, pandas as pd
os.chdir(sys.argv[1])  # repo/work/notebooks
import IPython.display as d; d.display = lambda *a, **k: None
nb = json.load(open('w07_action_playbook.ipynb', encoding='utf-8'))
g = {'display': lambda *a, **k: None}
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code': continue
    src = ''.join(c['source'])
    if 'w07_action_queue' in src or 'savefig' in src or 'json.dump(' in src: continue  # no file writes
    exec(compile(src.replace('display(', '(lambda *a, **k: None)('), f'cell{i}', 'exec'), g)
    if any('last7' in k for k in g.get('OOFS', {})): break
O = g['OOFS']; print('OOFS keys:', list(O)[:12])
k = [k for k in O if 'last7' in str(k) and 'wk2' in str(k)] or [k for k in O if 'last7' in str(k)]
print('using', k)
sc = O[k[0]]; sc = sc[0] if isinstance(sc, tuple) else sc
fr, y2, folds = g['frame'], g['y2'], g['folds_g']
top = g['order'](sc, g['imp'])[:1000]
t = fr.iloc[top].assign(y=y2[top])
vc = t.client_hash_id.value_counts()
c0 = vc.index[0]
print('top client share', vc.iloc[0] / 1000, 'its decay rate in top1000', t[t.client_hash_id == c0].y.mean(),
      'its overall wk2 base rate', y2[fr.client_hash_id.values == c0].mean(), 'rest of top1000', t[t.client_hash_id != c0].y.mean())
fold_of = np.empty(len(fr), int)
for f, (_, te) in enumerate(folds): fold_of[te] = f
for f, (_, te) in enumerate(folds):
    o = te[np.argsort(-sc[te])][:200]
    print('fold', f, 'n', len(te), 'mean score', round(sc[te].mean(), 3), 'base', round(y2[te].mean(), 3), 'p@200 within fold', round(y2[o].mean(), 3), 'share of pooled top1000', (fold_of[top] == f).mean())

res = {'model': list(k[0]), 'pooled_p@1000': float(y2[top].mean()), 'top_client_share_of_top1000': float(vc.iloc[0] / 1000),
       'top_client_decay_rate_in_top1000': float(t[t.client_hash_id == c0].y.mean()),
       'top_client_overall_wk2_base_rate': float(y2[fr.client_hash_id.values == c0].mean()),
       'rest_of_top1000_decay_rate': float(t[t.client_hash_id != c0].y.mean()), 'folds': []}
for f, (_, te) in enumerate(folds):
    o = te[np.argsort(-sc[te])][:200]
    res['folds'].append({'fold': f, 'n': int(len(te)), 'base_rate': float(y2[te].mean()), 'p@200_within_fold': float(y2[o].mean()),
                         'share_of_pooled_top1000': float((fold_of[top] == f).mean())})
ordr = g['order'](sc, g['imp']); cl = fr.client_hash_id.values
for cap in (50, 100):
    seen, pick = {}, []
    for i in ordr:
        if seen.get(cl[i], 0) < cap:
            seen[cl[i]] = seen.get(cl[i], 0) + 1; pick.append(i)
            if len(pick) == 1000: break
    pick = np.array(pick)
    res[f'cap{cap}_p@1000'] = float(y2[pick].mean()); res[f'cap{cap}_clients_in_top1000'] = int(len(set(cl[pick])))
    rp, rseen = [], {}
    for i in g['order'](g['b_score'], g['imp']):
        if rseen.get(cl[i], 0) < cap:
            rseen[cl[i]] = rseen.get(cl[i], 0) + 1; rp.append(i)
            if len(rp) == 1000: break
    res[f'rule_cap{cap}_p@1000'] = float(y2[np.array(rp)].mean())
res['base_rate_wk2'] = float(y2.mean())
json.dump(res, open('../outputs/w08_p1000_check.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'folds'}, indent=1))
