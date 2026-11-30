#!/usr/bin/env python3
"""HW2 SwiGLU extra credit: controlled 2-seed learning-rate and token-budget ablations.

Reuses the completed GELU baseline in task2_training_recipe/sweeps/hw2_recipe,
plus the existing optional SwiGLU baseline from `run_hw2.py --phase swiglu`.

Examples:
    python scripts/run_swiglu_extra.py --phase check
    python scripts/run_swiglu_extra.py --phase core
    python scripts/run_swiglu_extra.py --phase budget
    python scripts/run_swiglu_extra.py --phase analyze
    python scripts/run_swiglu_extra.py --phase status
    python scripts/run_swiglu_extra.py --phase all
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LLM = (Path.home() / 'LLM-from-scratch-HW1' /
               'DeepDataMiningLearning' / 'DeepDataMiningLearning' / 'llm')
OUTPUT = ROOT / 'task2_training_recipe' / 'swiglu_extra_credit'
BASE_RECIPE = ROOT / 'task2_training_recipe' / 'sweeps' / 'hw2_recipe'
SWIGLU_BASE = ROOT / 'task2_training_recipe' / 'sweeps' / 'hw2_recipe_swiglu'
LR_SWEEP = ROOT / 'task2_training_recipe' / 'sweeps' / 'hw2_swiglu_lr'
BUDGET_SWEEP = ROOT / 'task2_training_recipe' / 'sweeps' / 'hw2_swiglu_budget'
EXPECTED_SEEDS = [1337, 42]

GROUPS = {
    'gelu_1k': (BASE_RECIPE, 'rmsnorm_rope'),
    'swiglu_1k': (SWIGLU_BASE, 'rmsnorm_rope_swiglu'),
    'swiglu_lr_half': (LR_SWEEP, 'swiglu_lr0p0005'),
    'swiglu_lr_double': (LR_SWEEP, 'swiglu_lr0p0020'),
    'gelu_2k': (BUDGET_SWEEP, 'gelu_2000_steps'),
    'swiglu_2k': (BUDGET_SWEEP, 'swiglu_2000_steps'),
}
LABELS = {
    'gelu_1k': 'GELU, LR 0.001, 1k steps',
    'swiglu_1k': 'SwiGLU, LR 0.001, 1k steps',
    'swiglu_lr_half': 'SwiGLU, LR 0.0005, 1k steps',
    'swiglu_lr_double': 'SwiGLU, LR 0.002, 1k steps',
    'gelu_2k': 'GELU, LR 0.001, 2k steps',
    'swiglu_2k': 'SwiGLU, LR 0.001, 2k steps',
}
COMPARISONS = [
    ('gelu_1k', 'swiglu_1k', 'SwiGLU vs GELU (same LR, 1k steps)'),
    ('swiglu_1k', 'swiglu_lr_half', 'Halve SwiGLU LR (1k steps)'),
    ('swiglu_1k', 'swiglu_lr_double', 'Double SwiGLU LR (1k steps)'),
    ('gelu_2k', 'swiglu_2k', 'SwiGLU vs GELU (same LR, 2k steps)'),
    ('gelu_1k', 'gelu_2k', 'Double training steps (GELU)'),
    ('swiglu_1k', 'swiglu_2k', 'Double training steps (SwiGLU)'),
]


def get_llm() -> Path:
    return Path(os.environ.get('NANOLM_DIR', str(DEFAULT_LLM))).expanduser().resolve()


def yaml_module():
    try:
        import yaml
    except ImportError as e:
        raise SystemExit('Missing PyYAML. Activate the existing nanolm .venv.') from e
    return yaml


def base_recipe() -> dict:
    p = ROOT / 'configs' / 'hw2_recipe.yaml'
    if not p.is_file():
        raise SystemExit(f'Missing {p}; run `python scripts/run_hw2.py --phase check` first.')
    return yaml_module().safe_load(p.read_text(encoding='utf-8'))


def new_specs() -> dict:
    original = base_recipe()
    modern = next((r['overrides'] for r in original['runs'] if r['name'] == 'rmsnorm_rope'), None)
    if modern is None:
        raise SystemExit('The required modern GELU control `rmsnorm_rope` is missing.')
    if modern.get('model.mlp') != 'gelu' or modern.get('train.optimizer') != 'adamw':
        raise SystemExit('Unexpected modern baseline settings; inspect your hw2_recipe.yaml.')
    if set(original.get('seeds') or []) != set(EXPECTED_SEEDS):
        raise SystemExit('The required recipe seeds must be 1337 and 42.')
    if int(original.get('common', {}).get('train.max_steps', 0)) != 1000:
        raise SystemExit('Expected 1,000-step baseline. Review config before continuing.')

    shared = {k: original[k] for k in ('base', 'out_dir', 'seeds', 'common')}
    lr_spec = {
        'name': 'hw2_swiglu_lr', **shared,
        'runs': [
            {'name': 'swiglu_lr0p0005', 'overrides': {
                **modern, 'model.mlp': 'swiglu', 'train.lr': 5e-4}},
            {'name': 'swiglu_lr0p0020', 'overrides': {
                **modern, 'model.mlp': 'swiglu', 'train.lr': 2e-3}},
        ],
    }
    budget_spec = {
        'name': 'hw2_swiglu_budget', **shared,
        'runs': [
            {'name': 'gelu_2000_steps', 'overrides': {
                **modern, 'model.mlp': 'gelu', 'train.max_steps': 2000}},
            {'name': 'swiglu_2000_steps', 'overrides': {
                **modern, 'model.mlp': 'swiglu', 'train.max_steps': 2000}},
        ],
    }
    return {'lr': lr_spec, 'budget': budget_spec}


def make_config(phase: str) -> Path:
    yaml = yaml_module()
    spec = new_specs()[phase]
    path = ROOT / 'configs' / f'hw2_swiglu_{phase}.yaml'
    if path.exists():
        prior = yaml.safe_load(path.read_text(encoding='utf-8'))
        if prior != spec:
            raise SystemExit(f'Existing {path} differs; refusing to change an experiment in place.')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding='utf-8')
        print('Created:', path.relative_to(ROOT))
    return path


def run_cmd(cmd: list[str], *, cwd: Path, dry: bool = False):
    cmd = [str(x) for x in cmd]
    if sys.platform == 'darwin' and not dry and shutil.which('caffeinate'):
        cmd = ['/usr/bin/caffeinate', '-i', *cmd]
    print('$', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def sweep(phase: str, *, dry: bool = False) -> None:
    llm = get_llm()
    if not (llm / 'nanolm' / 'configs' / 'laptop' / 'L4q_gpt_fineweb_quick.yaml').exists():
        raise SystemExit(f'Missing professor nanolm at {llm}; set NANOLM_DIR.')
    path = make_config(phase)
    command = [sys.executable, '-m', 'nanolm.sweep', '--sweep', str(path)]
    if dry:
        command.append('--dry-run')
    run_cmd(command, cwd=llm, dry=dry)


def run_baseline(*, dry: bool = False) -> None:
    command = [sys.executable, str(ROOT / 'scripts' / 'run_hw2.py'), '--phase', 'swiglu']
    if dry:
        command.append('--dry-run')
    run_cmd(command, cwd=ROOT, dry=dry)


def get_run(group: str, seed: int):
    folder, prefix = GROUPS[group]
    d = folder / f'{prefix}_s{seed}'
    m = d / 'metrics.json'
    if not m.is_file():
        return None
    try:
        data = json.loads(m.read_text(encoding='utf-8'))
    except (ValueError, OSError):
        return None
    for k in ('val_bpb', 'params', 'tokens_seen'):
        if k not in data:
            raise ValueError(f'Incomplete {m}: missing {k}')
    return d, data


def status() -> None:
    for group in GROUPS:
        completed = sum(get_run(group, seed) is not None for seed in EXPECTED_SEEDS)
        purpose = ('completed mandatory baseline' if group == 'gelu_1k' else
                   'optional 1k baseline' if group == 'swiglu_1k' else
                   'optional LR hypothesis' if 'lr_' in group else
                   'optional token-budget hypothesis')
        print(f'{group:18} {completed}/2 completed — {purpose}')


def write_csv(path: Path, data: list[dict], fields: list[str]) -> None:
    with path.open('w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(data)
    print('Saved', path.relative_to(ROOT), f'({len(data)} rows)')


def plot_curves(groups: list[str], destination: Path, heading: str) -> bool:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plotted = False
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for group in groups:
        by_step = defaultdict(list)
        for seed in EXPECTED_SEEDS:
            found = get_run(group, seed)
            if not found:
                continue
            root, metrics = found
            log = root / 'eval_log.jsonl'
            if log.exists():
                for line in log.read_text(encoding='utf-8').splitlines():
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    if 'train_tokens' in item and 'bpb' in item:
                        by_step[int(item['train_tokens'])].append(float(item['bpb']))
            # Final full-validation metrics may use more tokens than periodic eval.
            # Keep the curve on the homogeneous periodic-evaluation definition.
            if not by_step:
                by_step[int(metrics['tokens_seen'])].append(float(metrics['val_bpb']))
        if by_step:
            xs = sorted(by_step)
            ys = [mean(by_step[x]) for x in xs]
            ax.plot([x / 1e6 for x in xs], ys, marker='.', label=LABELS[group])
            plotted = True
    if plotted:
        ax.set_xlabel('Training tokens (millions)')
        ax.set_ylabel('Validation bits per byte (lower is better)')
        ax.set_title(heading)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(destination, dpi=160, bbox_inches='tight')
        print('Saved', destination.relative_to(ROOT))
    plt.close(fig)
    return plotted


def fmt(num: float | None, digits: int = 4) -> str:
    return f'{num:.{digits}f}' if num is not None else '—'


def analyze() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    details: list[dict] = []
    by_group: dict[str, dict[int, dict]] = defaultdict(dict)
    for group in GROUPS:
        for seed in EXPECTED_SEEDS:
            found = get_run(group, seed)
            if found is None:
                continue
            _, m = found
            record = {
                'condition': group, 'seed': seed, 'val_bpb': float(m['val_bpb']),
                'params': int(m['params']), 'tokens_seen': int(m['tokens_seen']),
                'steps': int(m.get('steps') or 0),
                'train_minutes': round(float(m.get('train_time_sec') or 0) / 60, 2),
            }
            by_group[group][seed] = record
            details.append(record)
    write_csv(OUTPUT / 'swiglu_runs.csv', details,
              ['condition', 'seed', 'val_bpb', 'params', 'tokens_seen', 'steps', 'train_minutes'])

    paired = []
    for control, variant, description in COMPARISONS:
        common = sorted(set(by_group[control]) & set(by_group[variant]))
        if not common:
            continue
        delta = {seed: by_group[variant][seed]['val_bpb'] - by_group[control][seed]['val_bpb'] for seed in common}
        paired.append({
            'comparison': description, 'control': control, 'variant': variant,
            'paired_seeds': len(common), 'delta_seed_1337': delta.get(1337, ''),
            'delta_seed_42': delta.get(42, ''),
            'mean_delta_bpb': mean(delta.values()),
            'sample_sd_delta_bpb': stdev(delta.values()) if len(delta) >= 2 else '',
        })
    write_csv(OUTPUT / 'swiglu_paired_differences.csv', paired,
              ['comparison', 'control', 'variant', 'paired_seeds',
               'delta_seed_1337', 'delta_seed_42', 'mean_delta_bpb', 'sample_sd_delta_bpb'])

    have_lr_chart = plot_curves(['gelu_1k', 'swiglu_1k', 'swiglu_lr_half', 'swiglu_lr_double'],
                OUTPUT / 'swiglu_lr_curves.png', 'SwiGLU ablation: learning-rate sensitivity')
    have_budget_chart = bool(by_group['gelu_2k'] or by_group['swiglu_2k']) and plot_curves(
                ['gelu_1k', 'swiglu_1k', 'gelu_2k', 'swiglu_2k'],
                OUTPUT / 'swiglu_budget_curves.png', 'SwiGLU ablation: training-token budget')

    lines = [
        '# HW2 Extra Credit — Investigating SwiGLU on FineWeb', '',
        '## Hypotheses and controls', '',
        'The baseline uses the completed `rmsnorm_rope` GELU/AdamW/cosine recipe, '
        'with two seeds (1337, 42), 1,000 steps and 16,384 training tokens per step. '
        'The SwiGLU baseline changes only `model.mlp`. The LR study changes only '
        'the peak learning rate (0.0005, 0.001, 0.002) for SwiGLU. '
        'The optional training-budget study compares GELU and SwiGLU at 2,000 steps '
        '(32.768M training tokens) with the same schedule family.', '',
        'Both seeds see the FineWeb data in the same sequential order, so seed-paired '
        'differences reflect model initialization and other training randomness, '
        'not variation in data order. All runs use the same validation configuration.', '',
        '## Recorded results', '',
        '| Condition | Seed 1337 bpb | Seed 42 bpb | Mean bpb | Total parameters |',
        '|---|---:|---:|---:|---:|',
    ]
    for group in GROUPS:
        vals = by_group[group]
        if not vals:
            continue
        param_count = next(iter(vals.values()))['params']
        lines.append(f"| {LABELS[group]} | {fmt(vals.get(1337, {}).get('val_bpb'))} | "
                     f"{fmt(vals.get(42, {}).get('val_bpb'))} | "
                     f"{fmt(mean(v['val_bpb'] for v in vals.values()))} | {param_count:,} total |")
    lines += ['', '## Paired comparisons', '',
              '*Delta = variant minus control; negative means the variant improved.*', '',
              '| Comparison | Seed 1337 Δ | Seed 42 Δ | Mean Δ bpb |',
              '|---|---:|---:|---:|']
    for p in paired:
        lines.append(f"| {p['comparison']} | {fmt(p['delta_seed_1337'] if isinstance(p['delta_seed_1337'], float) else None)} | "
                     f"{fmt(p['delta_seed_42'] if isinstance(p['delta_seed_42'], float) else None)} | "
                     f"{fmt(p['mean_delta_bpb'])} |")
    lines += ['', '## Learning curves', '']
    if have_lr_chart:
        lines += ['![Learning-rate ablation](../task2_training_recipe/swiglu_extra_credit/swiglu_lr_curves.png)', '']
    if have_budget_chart:
        lines += ['![Training-budget ablation](../task2_training_recipe/swiglu_extra_credit/swiglu_budget_curves.png)', '']
    lines += ['## Interpretation', '']
    for p in paired:
        if p['paired_seeds'] < 2:
            lines.append(f"- **Incomplete comparison:** {p['comparison']} has just {p['paired_seeds']} matched seed.")
        else:
            direction = 'lower' if p['mean_delta_bpb'] < 0 else 'higher'
            lines.append(f"- **{p['comparison']}:** mean paired change {p['mean_delta_bpb']:+.4f} bpb "
                         f"({direction} is {'better' if direction == 'lower' else 'worse'}).")
    if not paired:
        lines.append('Paired evidence pending. Finish the baseline SwiGLU and LR runs.')
    lines += ['', '## Limitations', '',
              'Only two initialization seeds were used per condition. The SwiGLU feed-forward '
              'variant may differ slightly in parameter count or FLOPs from GELU, so inspect '
              'the exported counts before claiming a perfectly matched parameter budget. '
              'The LR experiments have the same token budget; the separate 2×-token study '
              'stretches cosine decay across twice the steps, so it tests a practical longer '
              'training recipe, not tokens independent of scheduling. This is a small-budget '
              'result, not evidence for or against SwiGLU at much larger model scales.', '',
              '## Reproduction', '',
              '`python scripts/run_hw2.py --phase swiglu`', '',
              '`python scripts/run_swiglu_extra.py --phase lr`', '',
              '`python scripts/run_swiglu_extra.py --phase budget` (optional)', '',
              '`python scripts/run_swiglu_extra.py --phase analyze`', '',
              'Reference: [professor’s nanolm HW2 assignment](https://github.com/lkk688/'
              'DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/'
              'TUTORIAL_nanolm.md#hw-2--tokenizers-and-pre-training-on-web-text-parts-12).',
    ]
    out = ROOT / 'report' / 'HW2_SwiGLU_Extra_Credit.md'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('Saved', out.relative_to(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=('check', 'baseline', 'lr', 'budget', 'core', 'all', 'analyze', 'status'), default='check')
    p.add_argument('--dry-run', action='store_true', help='Validate yaml with professor sweep; do not train')
    args = p.parse_args()
    if args.phase == 'status':
        status(); return
    if args.phase == 'analyze':
        analyze(); return
    if args.phase == 'check':
        for phase in ('lr', 'budget'):
            sweep(phase, dry=True)
        status()
        return
    if args.phase in ('baseline', 'core', 'all'):
        run_baseline(dry=args.dry_run)
    if args.phase in ('lr', 'core', 'all'):
        sweep('lr', dry=args.dry_run)
    if args.phase in ('budget', 'all'):
        sweep('budget', dry=args.dry_run)
    if not args.dry_run:
        analyze()
        status()


if __name__ == '__main__':
    main()
