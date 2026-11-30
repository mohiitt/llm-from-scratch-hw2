#!/usr/bin/env python3
"""Regenerate the two-seed periodic GELU-versus-SwiGLU 2k learning-gap figure.

Usage from HW2 project root:
    python analysis/plot_swiglu_gap.py

Requires matplotlib and the original eval_log.jsonl files under the HW2 sweeps.
No training is performed.
"""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
logs = root / 'task2_training_recipe/sweeps/hw2_swiglu_budget'
if not logs.is_dir():
    raise SystemExit('Missing original budget run logs: ' + str(logs))
vals = {}
for arm in ('gelu', 'swiglu'):
    for seed in (1337, 42):
        path = logs / f'{arm}_2000_steps_s{seed}/eval_log.jsonl'
        vals[(arm,seed)] = {int(x['step']): float(x['bpb']) for line in path.read_text().splitlines() if (x := json.loads(line)).get('step')}
rows=[]
for step in sorted(set(vals['gelu', 1337]) & set(vals['swiglu', 1337])):
    d1=vals['swiglu',1337][step]-vals['gelu',1337][step]
    d2=vals['swiglu',42][step]-vals['gelu',42][step]
    rows.append(dict(step=step, tokens=step*16384, seed_1337_delta=d1, seed_42_delta=d2, mean_delta=(d1+d2)/2))
out=root/'analysis';out.mkdir(exist_ok=True)
with (out/'swiglu_vs_gelu_2k_periodic_gap.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
fig,ax=plt.subplots(figsize=(8.6,4.1))
for seed,marker in [(1337,'o'),(42,'s')]:
    ax.plot([r['step'] for r in rows],[r[f'seed_{seed}_delta'] for r in rows],marker=marker,alpha=.65,label=f'Seed {seed}')
ax.plot([r['step'] for r in rows],[r['mean_delta'] for r in rows],color='black',marker='D',linewidth=2.3,label='Two-seed mean')
ax.axhline(0,ls='--',color='gray',lw=1)
ax.set_xlabel('Optimizer steps (16,384 sampled tokens per step)')
ax.set_ylabel('Periodic validation bpb: SwiGLU minus GELU')
ax.set_title('SwiGLU early lead narrows; no crossover by 32.768M tokens')
ax.legend(loc='lower right',fontsize=9);ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(root/'figures/swiglu_gelu_gap_2k.png',dpi=180)
print('Saved',root/'figures/swiglu_gelu_gap_2k.png')
