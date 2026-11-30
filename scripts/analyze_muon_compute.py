#!/usr/bin/env python3
"""Read the optional Muon compute-scaling sweep, compare with completed 256x4 recipe results.

Run from anywhere; locates repo relative to this script.
Does not modify any existing mandatory run outputs.
"""
from pathlib import Path
import csv
import json
import statistics
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1337, 42)
NEW = ROOT / 'task3_scaling' / 'muon_compute' / 'sweeps' / 'hw2_muon_compute'
OLD = ROOT / 'task2_training_recipe' / 'sweeps' / 'hw2_recipe'
OUT = ROOT / 'task3_scaling' / 'muon_compute' / 'analysis'
MODELS = [
    ('small_1x', NEW, 'muon_dim192_layers3_1x', 1525056, 16_384_000),
    ('small_2x', NEW, 'muon_dim192_layers3_2x', 1525056, 32_768_000),
    ('small_equal_flops', NEW, 'muon_dim192_layers3_compute_matched', 1525056, 36_634_624),
    ('large_1x', OLD, 'wsd_muon', 3410176, 16_384_000),
]

def retrieve(sweep, name, seed):
    p = sweep / f'{name}_s{seed}' / 'metrics.json'
    if not p.is_file():
        return None, p
    d = json.loads(p.read_text())
    val = d.get('val_bpb')
    if val is None or not math.isfinite(float(val)):
        raise ValueError(f'No finite final val_bpb in {p}')
    return float(val), p

def main():
    rows=[]
    for group,sweep,name,params,tokens in MODELS:
        for seed in SEEDS:
            val,p=retrieve(sweep,name,seed)
            if val is None:
                print('MISSING',p)
                continue
            rows.append({'group':group,'seed':seed,'params_total':params,'tokens_seen':tokens,
                         'estimated_pflops':round(6*params*tokens/1e15,6),'val_bpb':val})
    OUT.mkdir(parents=True, exist_ok=True)
    columns=['group','seed','params_total','tokens_seen','estimated_pflops','val_bpb']
    with open(OUT/'muon_compute_runs.csv','w',newline='') as f:
        w=csv.DictWriter(f,columns);w.writeheader();w.writerows(rows)
    print('\nGroup means:')
    by={}
    for group,*_ in MODELS:
        r=[x for x in rows if x['group']==group]
        if not r:continue
        by[group]={x['seed']:x['val_bpb'] for x in r}
        print(f'{group:<20} n={len(r)} mean={statistics.mean(x["val_bpb"] for x in r):.4f}',
              f'est_PFLOPs={r[0]["estimated_pflops"]:.3f}')
    for a,b in [('small_2x','large_1x'),('small_equal_flops','large_1x'),('small_1x','small_2x')]:
        available=set(by.get(a,{})) & set(by.get(b,{}))
        if len(available)!=2:
            print('PAIR INCOMPLETE:',a,b,'seeds',sorted(available))
            continue
        diffs=[by[a][seed]-by[b][seed] for seed in sorted(available)]
        print(f'{a} minus {b}: paired deltas {[round(d,4) for d in diffs]}, mean {statistics.mean(diffs):+.4f} bpb')
    if rows:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(8.6,5.7))
            byrow={g:[r for r in rows if r['group']==g] for g,*_ in MODELS}
            for group, group_rows in byrow.items():
                if not group_rows:continue
                m=statistics.mean(r['val_bpb'] for r in group_rows)
                xx=group_rows[0]['estimated_pflops']
                ax.scatter([xx],[m],s=80,label=f'{group} (n={len(group_rows)})')
                ax.annotate(group,(xx,m),xytext=(7,7),textcoords='offset points',fontsize=8)
            ax.set_xlim(0.12,0.37)
            ax.set_xlabel('Estimated training PFLOPs (6 x total params x tokens)')
            ax.set_ylabel('Final validation bpb (lower is better)')
            ax.set_title('Muon: more parameters or more training tokens?')
            ax.grid(alpha=.25); fig.tight_layout()
            fig.savefig(OUT/'muon_compute_comparison.png',dpi=180)
            plt.close(fig)
        except ImportError:
            print('matplotlib not installed; CSV and text comparison are still saved')
    print('\nSaved',OUT/'muon_compute_runs.csv')
    if len(rows)<8:
        print('Not all 8 expected observations are present. Do not interpret incomplete pairs.')

if __name__=='__main__':
    main()
