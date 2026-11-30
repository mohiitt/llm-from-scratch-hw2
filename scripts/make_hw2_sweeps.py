#!/usr/bin/env python3
"""Generate professor-compatible nanolm sweep YAMLs for LLM HW2.

Only experiment configuration changes; nanolm's training code is reused unchanged.
Run from any directory after activating the professor's existing Python environment.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LLM = Path.home() / 'LLM-from-scratch-HW1' / 'DeepDataMiningLearning' / 'DeepDataMiningLearning' / 'llm'


def get_llm_dir() -> Path:
    return Path(os.environ.get('NANOLM_DIR', str(DEFAULT_LLM))).expanduser().resolve()


def save_yaml(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(obj, sort_keys=False, allow_unicode=True), encoding='utf-8')
    print('Wrote', path.relative_to(ROOT))


def common(llm: Path, *, eval_tokens: int, eval_every: int = 250) -> dict:
    # Disabling wall-clock limits is essential: fixed token budget is the assignment's control.
    return {
        'train.max_time_sec': 0.0,
        'train.save_checkpoint': False,
        'train.eval_every': eval_every,
        'train.log_every': 50,
        'train.eval_tokens': eval_tokens,
        'eval.sample_tokens': 0,
        'eval.final_eval_tokens': 0 if eval_tokens == 0 else 2097152,
        'data.cache_dir': str(llm / 'data' / 'nanolm'),
    }


def tokenizer_spec(llm: Path, minimal: bool = False) -> dict:
    # Identical to professor's laptop_tokenizers.yaml names/overrides, including the
    # memory-reduction control for GPT-2 BPE (batch 8 x grad_accum 4 = batch 32).
    runs = [
        {'name': 'char', 'overrides': {'data.tokenizer': 'char'}},
        {'name': 'byte', 'overrides': {'data.tokenizer': 'byte'}},
        {'name': 'word_2048', 'overrides': {'data.tokenizer': 'word:2048'}},
        {'name': 'word_8192', 'overrides': {'data.tokenizer': 'word:8192'}},
        {'name': 'sp_bpe_512', 'overrides': {'data.tokenizer': 'sp_train:bpe:512'}},
        {'name': 'sp_bpe_2048', 'overrides': {'data.tokenizer': 'sp_train:bpe:2048'}},
        {'name': 'sp_unigram_2048', 'overrides': {'data.tokenizer': 'sp_train:unigram:2048'}},
        {'name': 'gpt2_bpe', 'overrides': {
            'data.tokenizer': 'gpt2', 'train.batch_size': 8, 'train.grad_accum': 4}},
    ]
    if minimal:
        names = {'char', 'byte', 'word_2048', 'sp_bpe_512', 'gpt2_bpe'}
        runs = [r for r in runs if r['name'] in names]
    return {
        'name': 'hw2_tokenizers',
        'base': str(llm / 'nanolm' / 'configs' / 'laptop' / 'L3_tokenizer.yaml'),
        'out_dir': str(ROOT / 'task1_tokenizers'),
        'seeds': [1337],
        'common': {
            **common(llm, eval_tokens=0),
            'train.max_steps': 2000,
            'train.seq_len': 256,
            'train.batch_size': 32,
            'train.grad_accum': 1,
        },
        'runs': runs,
    }


def recipe_spec(llm: Path) -> dict:
    # Baseline from 03_gpt_fineweb, not L4q's inherited Muon/WSD defaults.
    # Each variant changes ONLY the stated experimental factor(s).
    base_recipe = {
        'model.norm': 'layernorm', 'model.pos': 'learned',
        'model.bias': True, 'model.mlp': 'gelu',
        'train.optimizer': 'adamw', 'train.schedule': 'cosine',
        'train.lr': 1e-3, 'train.embed_lr': 0.0,
        'train.weight_decay': 0.1,
        'train.min_lr_frac': 0.0,
    }
    modern = {**base_recipe, 'model.norm': 'rmsnorm', 'model.pos': 'rope', 'model.bias': False}
    wsd = {**modern, 'train.schedule': 'wsd', 'train.warmdown_frac': 0.3}
    muon = {**wsd, 'train.optimizer': 'muon', 'train.lr': 3e-3,
            'train.embed_lr': 3e-3, 'train.matrix_lr': 0.02}
    return {
        'name': 'hw2_recipe',
        'base': str(llm / 'nanolm' / 'configs' / 'laptop' / 'L4q_gpt_fineweb_quick.yaml'),
        'out_dir': str(ROOT / 'task2_training_recipe'),
        'seeds': [1337, 42],
        'common': {
            **common(llm, eval_tokens=262144),
            'train.max_steps': 1000,
            'train.batch_size': 16, 'train.seq_len': 512, 'train.grad_accum': 2,
            'model.dim': 256, 'model.n_layers': 4, 'model.n_heads': 4,
        },
        'runs': [
            {'name': 'gpt_textbook', 'overrides': base_recipe},
            {'name': 'rmsnorm_rope', 'overrides': modern},
            {'name': 'wsd_adamw', 'overrides': wsd},
            {'name': 'wsd_muon', 'overrides': muon},
        ],
    }


def scaling_spec(llm: Path) -> dict:
    # Use the same controlled WSD + AdamW + GELU recipe at every size.
    recipe = {
        'model.norm': 'rmsnorm', 'model.pos': 'rope',
        'model.bias': False, 'model.mlp': 'gelu',
        'train.optimizer': 'adamw', 'train.lr': 1e-3,
        'train.embed_lr': 0.0, 'train.schedule': 'wsd',
        'train.warmdown_frac': 0.3, 'train.min_lr_frac': 0.0,
        'train.weight_decay': 0.1,
    }
    return {
        'name': 'hw2_scaling',
        'base': str(llm / 'nanolm' / 'configs' / 'laptop' / 'L4q_gpt_fineweb_quick.yaml'),
        'out_dir': str(ROOT / 'task3_scaling'),
        'seeds': [1337],
        'common': {
            **common(llm, eval_tokens=262144),
            'train.max_steps': 1000,
            'train.batch_size': 16, 'train.seq_len': 512, 'train.grad_accum': 2,
            **recipe,
        },
        'runs': [
            {'name': 'dim128_layers2', 'overrides': {
                'model.dim': 128, 'model.n_layers': 2, 'model.n_heads': 4}},
            {'name': 'dim192_layers3', 'overrides': {
                'model.dim': 192, 'model.n_layers': 3, 'model.n_heads': 4}},
            {'name': 'dim256_layers4', 'overrides': {
                'model.dim': 256, 'model.n_layers': 4, 'model.n_heads': 4}},
            {'name': 'dim384_layers6', 'overrides': {
                'model.dim': 384, 'model.n_layers': 6, 'model.n_heads': 6}},
            # Extra comparison to answer the 2x-model versus 2x-token question empirically.
            {'name': 'dim192_layers3_double_tokens', 'overrides': {
                'model.dim': 192, 'model.n_layers': 3, 'model.n_heads': 4,
                'train.max_steps': 2000}},
        ],
    }



def optional_swiglu_spec(llm: Path) -> dict:
    """Optional 2-seed modern MLP ablation; not part of the required 4 recipe arms."""
    main = recipe_spec(llm)
    modern = next(r for r in main['runs'] if r['name'] == 'rmsnorm_rope')
    return {
        **main,
        'name': 'hw2_recipe_swiglu',
        'runs': [{'name': 'rmsnorm_rope_swiglu', 'overrides': {
            **modern['overrides'], 'model.mlp': 'swiglu'}}],
    }


def optional_scaling_lr_spec(llm: Path) -> dict:
    """Optional same-size, same-budget LR sensitivity for the largest GPT."""
    main = scaling_spec(llm)
    largest = next(r for r in main['runs'] if r['name'] == 'dim384_layers6')
    return {
        **main,
        'name': 'hw2_scaling_lr',
        'runs': [{'name': 'dim384_layers6_lr3e4', 'overrides': {
            **largest['overrides'], 'train.lr': 3e-4}}],
    }

def generate(minimal_tokenizers: bool = False) -> dict[str, Path]:
    llm = get_llm_dir()
    files = {
        'tokenizers': ROOT / 'configs' / 'hw2_tokenizers.yaml',
        'recipe': ROOT / 'configs' / 'hw2_recipe.yaml',
        'scaling': ROOT / 'configs' / 'hw2_scaling.yaml',
        'swiglu': ROOT / 'configs' / 'hw2_recipe_swiglu.yaml',
        'scaling_lr': ROOT / 'configs' / 'hw2_scaling_lr.yaml',
    }
    save_yaml(files['tokenizers'], tokenizer_spec(llm, minimal_tokenizers))
    save_yaml(files['recipe'], recipe_spec(llm))
    save_yaml(files['scaling'], scaling_spec(llm))
    save_yaml(files['swiglu'], optional_swiglu_spec(llm))
    save_yaml(files['scaling_lr'], optional_scaling_lr_spec(llm))
    return files


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--minimal-tokenizers', action='store_true', help='Only 5 tokenizer runs')
    args = p.parse_args()
    print('nanolm:', get_llm_dir())
    generate(args.minimal_tokenizers)
