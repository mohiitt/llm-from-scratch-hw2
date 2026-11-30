#!/usr/bin/env python3
"""Prepare, dry-run, execute, and resume all LLM HW2 experiments.

Examples:
  python scripts/run_hw2.py --phase check
  python scripts/run_hw2.py --phase tokenizers
  python scripts/run_hw2.py --phase fix
  python scripts/run_hw2.py --phase recipe
  python scripts/run_hw2.py --phase scaling
  python scripts/run_hw2.py --phase all
  python scripts/run_hw2.py --phase analyze

All training runs use professor's nanolm.sweep. Sweep outputs live in this HW2 repo.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from make_hw2_sweeps import (ROOT, get_llm_dir, generate, common, save_yaml,
                             optional_swiglu_spec, optional_scaling_lr_spec)
import yaml

RUN_ROOTS = {
    'tokenizers': ROOT / 'task1_tokenizers' / 'sweeps' / 'hw2_tokenizers',
    'fix': ROOT / 'task1_tokenizers' / 'sweeps' / 'hw2_tokenizer_fix',
    'recipe': ROOT / 'task2_training_recipe' / 'sweeps' / 'hw2_recipe',
    'scaling': ROOT / 'task3_scaling' / 'sweeps' / 'hw2_scaling',
    'swiglu': ROOT / 'task2_training_recipe' / 'sweeps' / 'hw2_recipe_swiglu',
    'scaling_lr': ROOT / 'task3_scaling' / 'sweeps' / 'hw2_scaling_lr',
}


def invoke(args: list[str], llm: Path, *, dry_run=False):
    args = [str(x) for x in args]
    cmd = ([shutil.which('caffeinate') or 'caffeinate', '-i'] if
           sys.platform == 'darwin' and not dry_run and shutil.which('caffeinate') else []) + args
    print('\n$ ' + ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=llm, check=True)


def verify(llm: Path):
    expected = llm / 'nanolm' / 'configs' / 'laptop' / 'L4q_gpt_fineweb_quick.yaml'
    if not expected.is_file():
        raise SystemExit(f'Cannot find professor nanolm checkout at {llm}. Set NANOLM_DIR.')
    if Path(sys.prefix) == Path(getattr(sys, 'base_prefix', sys.prefix)):
        print('WARNING: no activated .venv detected; activate the professor venv first.')
    import importlib.util
    for package in ('torch', 'yaml', 'numpy', 'pandas', 'matplotlib', 'sentencepiece', 'tiktoken'):
        if importlib.util.find_spec(package) is None:
            raise SystemExit(f'Missing Python package {package}. Activate the HW1 nanolm .venv.')
    print('Professor nanolm:', llm)
    print('HW2 repository:', ROOT)
    print('Interpreter:', sys.executable)


def ensure_fineweb(llm: Path):
    train = llm / 'data' / 'golf' / 'fineweb10B_sp1024' / 'fineweb_train_000000.bin'
    val = llm / 'data' / 'golf' / 'fineweb10B_sp1024' / 'fineweb_val_000000.bin'
    model = llm / 'data' / 'golf' / 'tokenizers' / 'fineweb_1024_bpe.model'
    if all(p.exists() for p in (train, val, model)):
        print('[data] Existing FineWeb shards + tokenizer found; reusing')
        return
    print('[data] FineWeb is missing; fetching with professor nanolm.prepare')
    invoke([sys.executable, '-m', 'nanolm.prepare', '--golf-shards', '1', '--dest', 'data/golf'], llm)
    missing = [str(p) for p in (train, val, model) if not p.exists()]
    if missing:
        raise SystemExit(f'FineWeb prepare did not create expected files: {missing}')


def sweep(llm: Path, path: Path, *, dry_run: bool = False, reclaim: bool = False):
    cmd = [sys.executable, '-m', 'nanolm.sweep', '--sweep', str(path)]
    if dry_run:
        cmd.append('--dry-run')
    if reclaim and not dry_run:
        cmd.append('--reclaim')
    invoke(cmd, llm, dry_run=dry_run)
    if not dry_run:
        spec = yaml.safe_load(path.read_text(encoding='utf-8'))
        root = Path(spec['out_dir']) / 'sweeps' / spec['name']
        expected = len(spec['runs']) * len(spec.get('seeds') or [1337])
        count = len(list(root.glob('*/metrics.json')))
        if count < expected:
            raise SystemExit(f'Incomplete {spec["name"]}: {count}/{expected} runs finished. '
                             f'Inspect {root}/*/stdout.log and rerun the phase to retry.')


def read_jsonl(path: Path):
    if not path.exists():
        return []
    result = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            result.append(json.loads(line))
    return result


def create_fix_sweep(llm: Path) -> Path:
    originals = yaml.safe_load((ROOT / 'configs' / 'hw2_tokenizers.yaml').read_text())
    candidates = []
    for item in originals['runs']:
        name = item['name']
        if name not in ('gpt2_bpe', 'word_8192', 'sp_bpe_2048', 'sp_unigram_2048', 'word_2048'):
            continue
        run_dir = RUN_ROOTS['tokenizers'] / f'{name}_s1337'
        metrics_file = run_dir / 'metrics.json'
        if not metrics_file.exists():
            continue
        m = json.loads(metrics_file.read_text())
        curve = read_jsonl(run_dir / 'eval_log.jsonl')
        if not curve:
            continue
        # Same full validation span across cheap and final evaluations: see generated common.
        best = min(float(x['bpb']) for x in curve)
        final = float(m['val_bpb'])
        gap = final - best
        candidates.append((gap, name, item, best, final))
    if not candidates:
        raise SystemExit('Cannot run overfitting fix: finish the tokenizer sweep first.')
    candidates.sort(key=lambda r: (r[0], r[1] == 'gpt2_bpe'), reverse=True)
    gap, name, original, best, final = candidates[0]
    if gap < 0.005:
        print('CAUTION: no large-vocabulary tokenizer shows >=0.005 bpb degradation. ' 
              'The fix will be exploratory; do NOT claim demonstrated overfitting.')
    else:
        print(f'Overfitting candidate: {name}, best periodic {best:.4f}, final {final:.4f}, gap +{gap:.4f}')
    # Test stronger dropout at identical max_steps and optimizer schedule.
    runs = [{'name': f'{name}_dropout_0p30', 'overrides': {
        **original['overrides'], 'model.dropout': 0.30}}]
    spec = {
        'name': 'hw2_tokenizer_fix',
        'base': originals['base'],
        'out_dir': str(ROOT / 'task1_tokenizers'),
        'seeds': [1337],
        'common': originals['common'],
        'runs': runs,
    }
    path = ROOT / 'configs' / 'hw2_tokenizer_fix.yaml'
    path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding='utf-8')
    record = {'source_run': name, 'original_best_periodic_bpb': best,
              'original_final_bpb': final, 'original_final_minus_best_bpb': gap,
              'intervention': 'model.dropout: 0.10 -> 0.30; all other settings held fixed',
              'fix_run_name': runs[0]['name'],
              'overfitting_observed_threshold_0p005': gap >= 0.005}
    (ROOT / 'task1_tokenizers' / 'fix_selection.json').write_text(json.dumps(record, indent=2))
    print('Wrote', path)
    return path


def status():
    expected = {'tokenizers': 8, 'fix': 1, 'recipe': 8, 'scaling': 5,
                'swiglu': 2, 'scaling_lr': 1}
    for phase, root in RUN_ROOTS.items():
        count = len(list(root.glob('*/metrics.json'))) if root.exists() else 0
        print(f"{phase:12s}: {count} completed ({expected[phase]} expected; {'optional' if phase in ('swiglu','scaling_lr') else 'required/default'}) -> {root}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', default='check', choices=(
        'check', 'prepare', 'tokenizers', 'fix', 'recipe', 'scaling',
        'swiglu', 'scaling_lr', 'all', 'analyze', 'status'))
    p.add_argument('--dry-run', action='store_true', help='Validate sweeps; do not train')
    p.add_argument('--reclaim', action='store_true',
                   help='Release stale CLAIM files; only when no other HW2 sweep process is active')
    p.add_argument('--minimal-tokenizers', action='store_true',
                   help='Use five tokenizers (only before beginning any tokenizer runs)')
    args = p.parse_args()
    llm = get_llm_dir()
    if args.phase == 'status':
        status(); return
    verify(llm)
    # Do not rewrite an existing tokenizer spec and accidentally change its membership.
    tokenizer_cfg = ROOT / 'configs' / 'hw2_tokenizers.yaml'
    if args.minimal_tokenizers or not tokenizer_cfg.exists():
        if args.minimal_tokenizers and RUN_ROOTS['tokenizers'].exists() and list(RUN_ROOTS['tokenizers'].glob('*/metrics.json')):
            raise SystemExit('Tokenizer runs already exist: do not switch sweep membership mid-experiment.')
        generate(minimal_tokenizers=args.minimal_tokenizers)
    if args.phase == 'check':
        print('Validating all three sweeps against professor nanolm schema:')
        for key in ('tokenizers', 'recipe', 'scaling'):
            sweep(llm, ROOT / 'configs' / f'hw2_{key}.yaml', dry_run=True)
        return
    if args.phase == 'prepare':
        if args.dry_run:
            print('Would download one FineWeb shard + tokenizer if missing')
        else:
            ensure_fineweb(llm)
        return
    if args.phase == 'analyze':
        invoke([sys.executable, str(ROOT / 'scripts' / 'analyze_hw2.py')], llm)
        return
    phases = ['tokenizers', 'fix', 'recipe', 'scaling'] if args.phase == 'all' else [args.phase]
    for phase in phases:
        if phase == 'fix':
            if args.dry_run:
                print('Tokenizer fix sweep requires completed tokenizer metrics; skipping dry run.')
                continue
            path = create_fix_sweep(llm)
        else:
            path = ROOT / 'configs' / f'hw2_{phase}.yaml'
        if phase == 'swiglu' and not path.exists():
            save_yaml(path, optional_swiglu_spec(llm))
        if phase == 'scaling_lr' and not path.exists():
            save_yaml(path, optional_scaling_lr_spec(llm))
        if phase in ('recipe', 'scaling', 'swiglu', 'scaling_lr') and not args.dry_run:
            ensure_fineweb(llm)
        sweep(llm, path, dry_run=args.dry_run, reclaim=args.reclaim)
        if not args.dry_run:
            invoke([sys.executable, str(ROOT / 'scripts' / 'analyze_hw2.py'),
                    '--only', phase], llm)
    status()


if __name__ == '__main__':
    main()
