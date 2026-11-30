#!/usr/bin/env python3
"""Analyze HW2 nanolm sweeps using ONLY real saved metrics/eval logs.

Outputs machine-readable CSVs, figures, and report/HW2_RESULTS.md.
Safe to rerun after each experiment phase; incomplete tasks are marked as pending.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    'tokenizers': ROOT / 'task1_tokenizers' / 'sweeps' / 'hw2_tokenizers',
    'fix': ROOT / 'task1_tokenizers' / 'sweeps' / 'hw2_tokenizer_fix',
    'recipe': ROOT / 'task2_training_recipe' / 'sweeps' / 'hw2_recipe',
    'scaling': ROOT / 'task3_scaling' / 'sweeps' / 'hw2_scaling',
    'swiglu': ROOT / 'task2_training_recipe' / 'sweeps' / 'hw2_recipe_swiglu',
    'scaling_lr': ROOT / 'task3_scaling' / 'sweeps' / 'hw2_scaling_lr',
}
DISPLAY = {
    'char': 'Character', 'byte': 'Byte',
    'word_2048': 'Word (2048)', 'word_8192': 'Word (8192)',
    'sp_bpe_512': 'SentencePiece BPE (512)',
    'sp_bpe_2048': 'SentencePiece BPE (2048)',
    'sp_unigram_2048': 'SentencePiece Unigram (2048)',
    'gpt2_bpe': 'GPT-2 BPE (50257)',
    'gpt_textbook': 'Textbook GPT',
    'rmsnorm_rope': '+ RMSNorm / RoPE',
    'wsd_adamw': '+ WSD (AdamW control)',
    'wsd_muon': '+ Muon (under WSD)',
}


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def rows(root: Path) -> list[dict]:
    result = []
    if not root.exists():
        return result
    for file in sorted(root.glob('*/metrics.json')):
        m = json.loads(file.read_text(encoding='utf-8'))
        m['run_dir'] = str(file.parent)
        m['curve'] = load_jsonl(file.parent / 'eval_log.jsonl')
        cfg_path = file.parent / 'config.yaml'
        m['config'] = yaml.safe_load(cfg_path.read_text(encoding='utf-8')) if cfg_path.exists() else {}
        result.append(m)
    return result


def write_csv(path: Path, data: list[dict], columns: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as out:
        w = csv.DictWriter(out, fieldnames=columns, extrasaction='ignore')
        w.writeheader()
        w.writerows(data)
    print('Saved', path.relative_to(ROOT), '(' + str(len(data)) + ' rows)')


def fmt(x, decimals=4):
    if x is None or not math.isfinite(float(x)):
        return 'n/a'
    return f'{float(x):.{decimals}f}'


def mean(xs):
    return sum(xs) / len(xs) if xs else float('nan')


def sd(xs):
    return math.sqrt(sum((x - mean(xs))**2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else float('nan')


def md_table(headers, data):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |']
    for row in data:
        lines.append('| ' + ' | '.join(str(x) for x in row) + ' |')
    return '\n'.join(lines)


def save_chart(path: Path):
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches='tight')
    plt.close()
    print('Saved', path.relative_to(ROOT))


def analyze_tokenizers():
    data = rows(RUNS['tokenizers'])
    output = ROOT / 'task1_tokenizers'
    items = []
    for m in data:
        cfg = m['config']
        cache = Path(cfg.get('data', {}).get('cache_dir', ''))
        meta_file = cache / str(m.get('dataset')) / 'meta.json'
        metadata = json.loads(meta_file.read_text(encoding='utf-8')) if meta_file.exists() else {}
        n_train = metadata.get('n_train_tokens')
        # Exactly the same validation windows in periodic and final evaluation by design.
        checkpoints = [(int(c.get('step', -1)), float(c['bpb'])) for c in m['curve'] if 'bpb' in c]
        checkpoints.append((int(m['steps']), float(m['val_bpb'])))
        best_step, best_bpb = min(checkpoints, key=lambda item: item[1])
        final = float(m['val_bpb'])
        items.append({
            'name': m['name'], 'tokenizer': m.get('tokenizer'),
            'vocab_size': metadata.get('vocab_size'),
            'params': m.get('params'), 'train_tokens_in_corpus': n_train,
            'tokens_seen': m.get('tokens_seen'), 'passes': m['tokens_seen']/n_train if n_train else None,
            'steps': m['steps'], 'best_step': best_step,
            'best_val_bpb': best_bpb, 'final_val_bpb': final,
            'final_minus_best_bpb': max(0.0, final - best_bpb),
            'train_minutes': m.get('train_time_sec', 0)/60,
        })
    if not items:
        return 'Tokenizer study pending: no completed runs found.\n', [], []
    order = ['char','byte','word_2048','word_8192','sp_bpe_512','sp_bpe_2048','sp_unigram_2048','gpt2_bpe']
    items.sort(key=lambda r: order.index(r['name']) if r['name'] in order else 100)
    cols = list(items[0].keys())
    write_csv(output / 'tokenizer_results.csv', items, cols)
    plt.figure(figsize=(11, 5))
    xs = range(len(items))
    plt.plot(xs, [i['best_val_bpb'] for i in items], marker='o', label='Best full-validation bpb')
    plt.plot(xs, [i['final_val_bpb'] for i in items], marker='s', label='Final full-validation bpb')
    plt.xticks(list(xs), [i['name'] for i in items], rotation=30, ha='right')
    plt.ylabel('Validation bits per byte (lower is better)')
    plt.grid(alpha=0.25)
    plt.legend()
    save_chart(output / 'tokenizer_best_vs_final.png')
    fig, ax = plt.subplots(figsize=(9, 5))
    for m in data:
        curve = m['curve']
        if curve:
            ax.plot([c['train_tokens']/1e6 for c in curve],
                    [c['bpb'] for c in curve], label=m['name'])
    ax.set_xlabel('Sampled training tokens (millions)')
    ax.set_ylabel('Validation bpb (full val windows)')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    save_chart(output / 'tokenizer_curves.png')
    content = ['## Task 1 — Tokenizer study',
               'All runs use the same 2,000-step training budget (16,384,000 sampled tokens), '
               'but tokenizers have different token counts for the same text. “Passes” means '
               '`tokens_seen / encoded_training_tokens`: an **equivalent data-exposure ratio**, '
               'not a literal ordered epoch because the Shakespeare sampler uses random windows.\n',
               md_table(['Tokenizer', 'Vocab', 'Final bpb', 'Best bpb', 'Best step', 'Equivalent passes', 'Final − best'],
                        [[DISPLAY.get(i['name'],i['name']), i['vocab_size'] or 'n/a',
                          fmt(i['final_val_bpb']), fmt(i['best_val_bpb']), i['best_step'],
                          fmt(i['passes'],2), fmt(i['final_minus_best_bpb'])] for i in items]),
               '\n![Tokenizer bpb](../task1_tokenizers/tokenizer_best_vs_final.png)',
               '\n![Tokenizer learning curves](../task1_tokenizers/tokenizer_curves.png)',
               '\n**Why not compare per-token loss?** Tokenizers encode different amounts of '
               'text per token. Cross-entropy is measured in nats/token, so the unit changes '
               'between character, byte, word and BPE systems. Bits per byte divides total '
               'surprisal in bits by the UTF-8 byte count of the *same held-out text*: '
               '`bpb = loss/ln(2) × evaluated_tokens/evaluated_bytes`. This gives a '
               'tokenization-independent comparison.\n']
    return '\n\n'.join(content), items, data


def analyze_fix(tokenizer_items):
    fixed = rows(RUNS['fix'])
    path = ROOT / 'task1_tokenizers' / 'fix_selection.json'
    if not path.exists():
        return '### Large-vocabulary overfitting intervention\n\nPending: run `--phase fix` after the tokenizer study.\n'
    selection = json.loads(path.read_text())
    baseline = next((r for r in tokenizer_items if r['name'] == selection['source_run']), None)
    if not fixed or not baseline:
        return '### Large-vocabulary overfitting intervention\n\nSelected candidate ' + selection['source_run'] + '; intervention run pending.\n'
    f = fixed[0]
    delta = float(f['val_bpb'])-baseline['final_val_bpb']
    classification = ('Validation degradation after the best step is observed.'
                      if selection['overfitting_observed_threshold_0p005'] else
                      'No convincing late validation degradation was observed; treat this as exploratory regularization, not proven overfitting.')
    text = f'''### Large-vocabulary overfitting intervention

Selected tokenizer: **{selection['source_run']}**. Baseline best bpb {fmt(baseline['best_val_bpb'])}
(at step {baseline['best_step']}); baseline final bpb **{fmt(baseline['final_val_bpb'])}**.
Final minus best: **{fmt(baseline['final_minus_best_bpb'])}**. {classification}

**Intervention:** increase model dropout from **0.10 to 0.30**, keeping dataset,
tokenizer, random seed, model dimension/layers, optimizer, LR schedule, and 2,000-step
budget identical. Fixed model final bpb **{fmt(f['val_bpb'])}**; change versus
baseline = **{delta:+.4f} bpb** ({'improved' if delta < 0 else 'did not improve'}).

This controlled regularization test is not a checkpoint-restoration early-stopping experiment.
The best intermediate bpb comes from the saved full-validation logs; the model weights
at that intermediate step were not saved.\n'''
    write_csv(ROOT / 'task1_tokenizers' / 'fix_results.csv',
              [{'name':baseline['name'], 'val_bpb':baseline['final_val_bpb'], 'dropout':0.1},
               {'name':f['name'], 'val_bpb':f['val_bpb'], 'dropout':0.3}],
              ['name','val_bpb','dropout'])
    return text


def analyze_recipe():
    data = rows(RUNS['recipe'])
    if not data:
        return '## Task 2 — Training recipe\n\nPending.\n', [], []
    output = ROOT / 'task2_training_recipe'
    order = ['gpt_textbook','rmsnorm_rope','wsd_adamw','wsd_muon']
    grouped = defaultdict(dict)
    for m in data:
        grouped[m['name']][int(m['seed'])] = m
    table = []
    for name in order:
        seeds = grouped[name]
        vals = [float(m['val_bpb']) for m in seeds.values()]
        if not vals:
            continue
        table.append({'name':name, 'n_seeds':len(vals), 'mean_bpb':mean(vals),
                      'sample_sd':sd(vals),
                      'seed_1337':seeds.get(1337,{}).get('val_bpb'),
                      'seed_42':seeds.get(42,{}).get('val_bpb'),
                      'params':next(iter(seeds.values()))['params'],
                      'tokens_seen': next(iter(seeds.values()))['tokens_seen']})
    write_csv(output / 'recipe_results.csv', table, list(table[0].keys()))
    pairs = [('gpt_textbook', 'rmsnorm_rope', 'RMSNorm + RoPE vs textbook'),
             ('rmsnorm_rope', 'wsd_adamw', 'WSD vs cosine, both AdamW'),
             ('wsd_adamw', 'wsd_muon', 'Muon vs AdamW, both WSD')]
    pair_rows = []
    for a,b,label in pairs:
        matching = sorted(set(grouped[a]) & set(grouped[b]))
        diffs = {seed:float(grouped[b][seed]['val_bpb'])-float(grouped[a][seed]['val_bpb']) for seed in matching}
        pair_rows.append({'comparison':label, 'base':a,'variant':b,
                          'n_paired':len(diffs),
                          'delta_seed_1337':diffs.get(1337), 'delta_seed_42':diffs.get(42),
                          'mean_delta_bpb':mean(list(diffs.values())) if diffs else None,
                          'sample_sd_delta_bpb':sd(list(diffs.values())) if len(diffs)>1 else None})
    write_csv(output / 'recipe_paired_differences.csv', pair_rows, list(pair_rows[0].keys()))
    fig, ax = plt.subplots(figsize=(10,6))
    for name in order:
        by_token = defaultdict(list)
        for m in grouped[name].values():
            for e in m['curve']:
                if 'bpb' in e and 'train_tokens' in e:
                    by_token[int(e['train_tokens'])].append(float(e['bpb']))
        if not by_token:
            continue
        xs = sorted(by_token)
        ys = [mean(by_token[x]) for x in xs]
        ax.plot([x/1e6 for x in xs], ys, marker='.', label=DISPLAY[name])
        if all(len(by_token[x])>1 for x in xs):
            errs = [sd(by_token[x]) for x in xs]
            color = ax.lines[-1].get_color()
            ax.fill_between([x/1e6 for x in xs], [a-b for a,b in zip(ys,errs)],
                            [a+b for a,b in zip(ys,errs)], alpha=0.12, color=color)
    ax.set_xlabel('Training tokens seen (millions)')
    ax.set_ylabel('Periodic validation bpb')
    ax.set_title('HW2 recipe study — matched seeds and token budgets')
    ax.grid(alpha=0.25)
    ax.legend()
    save_chart(output / 'recipe_learning_curves.png')
    lines=['## Task 2 — Training recipe',
           'FineWeb SP-1024; GPT width 256 × 4 layers; 1,000 steps × 16,384 tokens/step '
           '(16.384M tokens each), seeds 1337 and 42. '
           'The WSD+AdamW arm controls the schedule so the Muon effect can be separated. '
           'All four arms use GELU, not SwiGLU; this is a deliberately controlled four-arm study. '
           'FineWeb uses a sequential sampler: both seeds see the same tokens in the same order, '
           'so paired seeds primarily measure initialization/randomness, not data-order variability. '
           'All arms set `train.min_lr_frac = 0.0`; the professor default cosine floor is 0.1. '
           'This comparison is not an exact replication of the professor baseline.\n',
           md_table(['Recipe','Seeds','Final bpb mean ± SD','1337','42'],
                    [[DISPLAY[t['name']], t['n_seeds'], f"{fmt(t['mean_bpb'])} ± {fmt(t['sample_sd'])}",
                      fmt(t['seed_1337']), fmt(t['seed_42'])] for t in table]),
           '\n**Paired differences (variant minus control; negative = improvement):**\n',
           md_table(['Change', 'Δ seed 1337','Δ seed 42','Mean Δ bpb'],
                    [[p['comparison'],fmt(p['delta_seed_1337']),fmt(p['delta_seed_42']),fmt(p['mean_delta_bpb'])]
                     for p in pair_rows]),
           '\n![FineWeb recipe curves](../task2_training_recipe/recipe_learning_curves.png)',
           '\n**Interpretation:** Use the paired differences above to name the biggest measured'
           ' gain. A change only counts as reproduced if its paired signs and size support it;'
           ' two seeds are insufficient for strong hypothesis tests. The professor’s 49M-token,'
           ' 6-layer results use another budget and include SwiGLU; do not compare exact bpb'
           ' values or claim to have tested SwiGLU here. The cosine minimum-LR '
           'fraction here is 0.0 rather than the professor default 0.1; this also '
           'prevents direct comparison of absolute reference bpb.\n']
    if all(p['n_paired']==2 for p in pair_rows):
        best = min(pair_rows, key=lambda p:p['mean_delta_bpb'])
        lines.append(f"**Biggest measured paired gain:** {best['comparison']} "
                     f"({best['mean_delta_bpb']:+.4f} mean bpb; negative is better).")
        for p in pair_rows:
            if p['mean_delta_bpb'] >= 0:
                lines.append(f"\n**No improvement at this budget:** {p['comparison']} "
                             f"({p['mean_delta_bpb']:+.4f}); consider learning-rate interactions, small seed count,"
                             " architecture size and limited tokens as possible explanations.")
    extra = rows(RUNS['swiglu'])
    if extra:
        modern_ref = grouped['rmsnorm_rope']
        alt = {int(m['seed']):m for m in extra if m['name']=='rmsnorm_rope_swiglu'}
        matched = sorted(set(modern_ref) & set(alt))
        deltas = [float(alt[z]['val_bpb']) - float(modern_ref[z]['val_bpb'])
                  for z in matched]
        if deltas:
            write_csv(output / 'optional_swiglu_paired.csv',
                [{'seed':z, 'gelu_bpb':float(modern_ref[z]['val_bpb']),
                  'swiglu_bpb':float(alt[z]['val_bpb']),
                  'delta_swiglu_minus_gelu':float(alt[z]['val_bpb'])-float(modern_ref[z]['val_bpb'])}
                 for z in matched],
                ['seed','gelu_bpb','swiglu_bpb','delta_swiglu_minus_gelu'])
            lines.append('### Optional SwiGLU comparison (not part of required four arms)')
            lines.append(f'SwiGLU minus GELU, paired on {len(matched)} initialization seeds '
                         f'with same data order: mean Δ bpb {mean(deltas):+.4f} '
                         '(negative means SwiGLU improves). This optional MLP change '
                         'can alter model parameter count; it is not parameter-matched.')
    return '\n\n'.join(lines),table,pair_rows


def analyze_scaling():
    data = rows(RUNS['scaling'])
    if not data:
        return '## Task 3 — Scaling\n\nPending.\n', [], []
    output = ROOT / 'task3_scaling'
    table=[]
    for m in data:
        cfg=m['config']
        model=cfg.get('model',{})
        total=float(m['params'])
        nonembed=float(m.get('params_non_embedding',0))
        tokens=float(m['tokens_seen'])
        table.append({'name':m['name'], 'dim':model.get('dim'),
                      'layers':model.get('n_layers'), 'heads':model.get('n_heads'),
                      'params_total':int(total),
                      'params_non_embedding':int(nonembed),
                      'tokens_seen':int(tokens), 'steps':m['steps'],
                      'train_flops_estimate':6*total*tokens,
                      'train_pflops_estimate':6*total*tokens/1e15,
                      'val_bpb':float(m['val_bpb'])})
    table.sort(key=lambda x:(x['params_non_embedding'], x['tokens_seen']))
    write_csv(output / 'scaling_results.csv',table,list(table[0].keys()))
    fixed = [r for r in table if 'double_tokens' not in r['name']]
    doubled = next((r for r in table if r['name'] == 'dim192_layers3_double_tokens'), None)

    # The parameter-scaling plot must hold the number of training tokens fixed.
    fig, ax = plt.subplots(figsize=(8.5, 5.3))
    for r in fixed:
        x, y = r['params_non_embedding'] / 1e6, r['val_bpb']
        ax.scatter(x, y, marker='o')
        ax.annotate(f"{r['dim']}×{r['layers']}", (x, y), xytext=(5, 6),
                    textcoords='offset points', fontsize=8)
    ax.plot([r['params_non_embedding']/1e6 for r in fixed],
            [r['val_bpb'] for r in fixed], linewidth=1.5)
    ax.set_xlabel('Non-embedding parameters (millions)')
    ax.set_ylabel('Final validation bpb (lower is better)')
    ax.grid(alpha=0.25)
    save_chart(output / 'scaling_bpb_vs_params.png')

    # FLOPs plot contains a genuinely different experimental treatment:
    # the 192×3 model trained with twice as many tokens.
    fig, ax = plt.subplots(figsize=(8.7, 5.4))
    ax.plot([r['train_pflops_estimate'] for r in fixed],
            [r['val_bpb'] for r in fixed], marker='o',
            label='Fixed tokens, varying model size')
    for r in fixed:
        ax.annotate(f"{r['dim']}×{r['layers']}",
                    (r['train_pflops_estimate'], r['val_bpb']),
                    xytext=(5, 6), textcoords='offset points', fontsize=8)
    if doubled is not None:
        ax.scatter([doubled['train_pflops_estimate']], [doubled['val_bpb']],
                   marker='D', s=82, label='192×3, twice the tokens', zorder=5)
        baseline = next((r for r in fixed if r['name'] == 'dim192_layers3'), None)
        if baseline is not None:
            ax.plot([baseline['train_pflops_estimate'], doubled['train_pflops_estimate']],
                    [baseline['val_bpb'], doubled['val_bpb']], '--', alpha=0.75,
                    label='192×3: more tokens')
        ax.annotate('192×3 (2× tokens)',
                    (doubled['train_pflops_estimate'], doubled['val_bpb']),
                    xytext=(6, -16), textcoords='offset points', fontsize=8)
    ax.set_xlabel('Estimated training FLOPs (PFLOPs; 6 × total params × tokens)')
    ax.set_ylabel('Final validation bpb (lower is better)')
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    save_chart(output / 'scaling_bpb_vs_flops.png')
    content=['## Task 3 — Scaling at a fixed training-token budget',
             'All four differently sized models use the same FineWeb tokenizer, '
             'RMSNorm/RoPE/GELU architecture, WSD+AdamW optimizer recipe, seed 1337, '
             'and exactly 16,384,000 training tokens. The extra fifth run doubles '
             'the tokens of the 192×3 model, for a targeted size-versus-data comparison. '
             'Learning rate is fixed at 1e-3 across all model sizes; a flat or worse '
             'result for the largest model could reflect an untuned learning rate '
             'rather than a true capacity limit.\n',
             md_table(['Model','Non-embedding params','Total params','Tokens (M)','Est. PFLOPs','Final bpb'],
                      [[f"{r['dim']} × {r['layers']}",f"{r['params_non_embedding']:,}",
                        f"{r['params_total']:,}",fmt(r['tokens_seen']/1e6,2),
                        fmt(r['train_pflops_estimate'],3),fmt(r['val_bpb'])] for r in fixed]),
             '\n![Scaling versus non-embedding parameters](../task3_scaling/scaling_bpb_vs_params.png)',
             '\n![Scaling versus estimated FLOPs](../task3_scaling/scaling_bpb_vs_flops.png)',
             '\n**FLOP accounting:** The plotted compute is the coarse approximation '
             '`6 × total_parameters × trained_tokens`. Embeddings and attention overhead '
             'make this approximate, not measured device FLOPs. Parameter-axis counts exclude embeddings. '
             'The FLOPs plot includes a separately marked double-token point, while '
             'the parameter plot contains only the four fixed-token models.']
    if len(fixed)>=2:
        improve=fixed[0]['val_bpb']-fixed[-1]['val_bpb']
        content.append(f"**Observed smallest→largest improvement:** {improve:+.4f} bpb (positive means the larger model is better). "
                       'Inspect the per-interval gains to judge flattening; with four points and one seed, '
                       'do not assert a scaling law or a universal saturation threshold. '
                       'The shared learning rate of 1e-3 has not been tuned for each size; '
                       'test an alternative LR before diagnosing capacity saturation.')
    more=next((r for r in table if r['name']=='dim192_layers3_double_tokens'),None)
    baseline=next((r for r in table if r['name']=='dim192_layers3'),None)
    bigger=next((r for r in table if r['name']=='dim256_layers4'),None)
    if more and baseline and bigger:
        content.append('### Direct check: approximately 2× larger versus 2× more training tokens')
        content.append(md_table(['Option','Non-embedding params','Tokens (M)','Estimated PFLOPs','Val bpb'],[
          ['Baseline: 192×3',str(baseline['params_non_embedding']),fmt(baseline['tokens_seen']/1e6,2),fmt(baseline['train_pflops_estimate'],3),fmt(baseline['val_bpb'])],
          ['Larger: 256×4',str(bigger['params_non_embedding']),fmt(bigger['tokens_seen']/1e6,2),fmt(bigger['train_pflops_estimate'],3),fmt(bigger['val_bpb'])],
          ['More data: 192×3, 2× tokens',str(more['params_non_embedding']),fmt(more['tokens_seen']/1e6,2),fmt(more['train_pflops_estimate'],3),fmt(more['val_bpb'])]]))
        ratio = bigger['params_non_embedding']/baseline['params_non_embedding']
        preferred = 'larger model' if bigger['val_bpb']<more['val_bpb'] else 'more training tokens'
        content.append(f"The larger candidate has **{ratio:.2f}× non-embedding parameters** "
                       f"(not necessarily exactly twice total FLOPs). Under the measured options, "
                       f"**{preferred}** achieved lower bpb ({min(bigger['val_bpb'],more['val_bpb']):.4f}). "
                       "The 2×-token run stretches the WSD schedule over twice the steps, so "
                       "this is a practical budget comparison rather than a perfectly isolated "
                       "data-only treatment. The approximate FLOP estimates make the cost difference explicit.")
    else:
        content.append('### 2× model versus 2× tokens\n\nPending: the extra 192×3 double-token '
                       'run directly tests this decision once all five scaling results are available.')
    extra_lr = rows(RUNS['scaling_lr'])
    original_largest = next((r for r in table if r['name']=='dim384_layers6'), None)
    lower_lr = next((r for r in extra_lr if r['name']=='dim384_layers6_lr3e4'), None)
    if original_largest and lower_lr:
        delta = float(lower_lr['val_bpb']) - float(original_largest['val_bpb'])
        content.append('### Optional LR sensitivity: largest 384×6 model')
        content.append(f'At 1e-3 LR, validation bpb was {fmt(original_largest["val_bpb"])}; '
                       f'at 3e-4 LR, bpb was {fmt(lower_lr["val_bpb"])} '
                       f'(lower-LR minus original = {delta:+.4f}). '
                       'Architecture, seed, schedule and token budget were held fixed. '
                       'A single alternate LR does not establish an optimal LR.')
    return '\n\n'.join(content), table, fixed


def build_report(parts):
    path = ROOT / 'report' / 'HW2_RESULTS.md'
    path.parent.mkdir(parents=True,exist_ok=True)
    intro='''# Language Models from Scratch — Homework 2: Results

**Dataset:** Tiny Shakespeare (tokenizers) and FineWeb SP-1024 (recipe/scaling).
**Hardware:** Record your actual Mac and GPU from `meta.json` when submitting.
**Reproducibility:** All results in this document are computed from saved `metrics.json`,
`eval_log.jsonl`, resolved `config.yaml` and cached tokenizer metadata. Nothing is imputed
for missing runs. Run `python scripts/run_hw2.py --phase analyze` to regenerate.

## Controlled-budget methodology

- **Tokenizer study:** same base GPT, seeds and sampled token budget; vocabularies differ,
  so *passes* differ. The training corpus, held-out text and bpb definition stay fixed.
- **Recipe study:** 4 variants × 2 matched seeds at 16.384M tokens on the same FineWeb shards.
  RMSNorm/RoPE is added first; WSD is compared with AdamW before Muon is introduced.
- **Scaling study:** 4 widths/depths on identical FineWeb token budgets and a fifth
  double-token control to inform the size/data trade-off.
- Time-based training cutoffs and model checkpoints are disabled so all runs end at
  their specified steps, not different wall-clock stopping points. Training is sequential
  on the Mac MPS backend. We use full validation for tokenizers and the same limited
  2,097,152-token final validation window for the FineWeb studies.

'''
    refs='''
## Limitations and references

**Limitations.** Tokenizer overfitting is assessed from periodic bpb measured over the
same full held-out windows. Large vocabularies have larger embedding layers. The
tokenizer study holds optimizer updates and tokens fixed, not *bytes seen* or compute.
The recipe has only two seeds; small deltas could be seed noise. Scaling has one seed
per size. A 6P approximation ignores some attention and optimizer overhead. A fixed
number of sampled FineWeb tokens is not equivalent to a full epoch of web text.

**Sources.** [Professor's nanolm tutorial](https://github.com/lkk688/DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/TUTORIAL_nanolm.md),
[professor's laptop quickstart](https://github.com/lkk688/DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/LAPTOP_QUICKSTART.md),
and the run-specific `config.yaml`, `metrics.json`, `train_log.jsonl`, `eval_log.jsonl`.
'''
    path.write_text(intro+'\n\n'.join(parts)+'\n'+refs,encoding='utf-8')
    print('Saved',path.relative_to(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', choices=('tokenizers','fix','recipe','scaling','swiglu','scaling_lr'),default=None)
    args=parser.parse_args()
    # Always regenerate unified document with any completed results; --only is retained
    # for command compatibility and limits figure/CSV refreshes for this phase only.
    tokenizer_text, tokenizer_items, _ = analyze_tokenizers()
    fix_text = analyze_fix(tokenizer_items)
    recipe_text, _, _ = analyze_recipe()
    scaling_text, _, _ = analyze_scaling()
    build_report([tokenizer_text, fix_text, recipe_text, scaling_text])
    if args.only:
        print('(Generated unified report; outputs of all completed phases are refreshed.)')

if __name__=='__main__':
    main()
