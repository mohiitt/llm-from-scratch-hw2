# Language Models from Scratch: Homework 2

**Tokenization, pre-training recipes, model scaling, and SwiGLU experiments**

A reproducible experimental study of small language models built with PyTorch and the instructor's [`nanolm`](https://github.com/lkk688/DeepDataMiningLearning) framework. Coursework for Language Models from Scratch at San José State University (Fall 2026).

The study covers **40 completed training runs** on an Apple M4 MacBook Air (PyTorch MPS, FP32). Every result is reported in **validation bits per byte (bpb, lower is better)**, so different tokenizers and model sizes can be compared on the same footing.

## Results at a glance

| Question | Answer | Key number |
|---|---|---|
| Best tokenizer (final bpb) | Word-2048 | **2.0814** bpb |
| Worst overfitting | GPT-2 BPE (50,257 vocab) | best 2.1691, final **2.9321** |
| Dropout fix for GPT-2 BPE | 0.10 to 0.30 | final **2.3541** (-0.5779, -19.7%) |
| Best training recipe | WSD + Muon | **1.8259** mean bpb (2 seeds) |
| Largest recipe step | RMSNorm + RoPE + no bias | **-0.3625** bpb (baseline not LR-tuned) |
| 2x model or 2x tokens? | 2x tokens | **1.9980** vs 2.0670 bpb, with less compute |
| Matched-compute check (Muon) | Smaller model, longer | **1.7953** vs 1.8259 bpb at 0.335 PFLOPs |
| SwiGLU vs GELU | SwiGLU ahead at both LRs tried | **-0.0922** (LR 0.001), **-0.0542** (LR 0.002) |

## Experiment budget

| Item | Value |
|---|---|
| Completed runs | 40 (22 mandatory, 6 Muon follow-up, 10 SwiGLU, 2 GELU LR control) |
| Hardware | Apple M4 MacBook Air, PyTorch MPS, FP32, no compilation |
| Tokens per standard run | 16.384M (FineWeb: 1,000 steps x 16,384; Shakespeare: 2,000 steps x 32 x 256) |
| Longer runs | 32.768M (2,000 steps), 36.635M (Muon, 2,236 steps) |
| Recorded training time | 630.3 min (10 h 30 min): 359.9 + 97.7 + 142.7 + 30.0 |
| FineWeb training shard | 100,000,512 tokens, larger than any single run |
| Seeds | 2 (1337, 42) for recipe, Muon and SwiGLU runs; 1 for tokenizers and scaling |

Training time excludes evaluation, plotting and setup. The total is well past the suggested 4 to 6 hour laptop budget, mostly because of the extra-credit and follow-up runs.

## Metric

Per-token loss is not comparable across tokenizers, because tokens cover different amounts of text. On Tiny Shakespeare the same training corpus is about 1.00M character tokens but only 0.30M GPT-2 BPE tokens. Bits per byte divides total surprisal by the byte count of the same held-out text:

```
bpb = (L / ln 2) x (N / B)
```

`L` is mean token cross-entropy in nats, `N` the number of tokens, `B` the number of UTF-8 bytes.

## Experiments and results

### Task 1: Tokenizer study (Tiny Shakespeare, 1 seed)

Eight tokenizers, same 16.384M sampled-token budget. "Passes" is sampled tokens divided by encoded corpus tokens.

| Tokenizer | Vocab | Best bpb | Final bpb | Passes | Final minus best |
|---|---:|---:|---:|---:|---:|
| Character | 65 | 2.1072 | 2.1165 | 16.32 | 0.0094 |
| Byte | 256 | 2.1086 | 2.1096 | 16.32 | 0.0009 |
| Word | 2,048 | 2.0306 | **2.0814** | 29.22 | 0.0508 |
| Word | 8,192 | 2.1065 | 2.3066 | 36.64 | 0.2001 |
| SentencePiece BPE | 512 | 2.1134 | 2.1547 | 29.30 | 0.0414 |
| SentencePiece BPE | 2,048 | 2.1106 | 2.3766 | 43.42 | 0.2660 |
| SentencePiece Unigram | 2,048 | 2.1087 | 2.3278 | 41.97 | 0.2191 |
| GPT-2 BPE | 50,257 | 2.1691 | 2.9321 | 54.26 | 0.7629 |

The gap between best and final bpb grows with exposure: about 0.001 to 0.009 at 16 passes, 0.041 to 0.051 at 29, 0.200 to 0.266 at 37 to 43, and 0.763 at 54. Vocabulary size and parameter count change together with exposure, so this is an association, not proof of cause.

**Overfitting fix (GPT-2 BPE):** raising dropout from 0.10 to 0.30 cut final bpb from 2.9321 to 2.3541. It is a partial fix. The dropout run's best periodic score was 2.1639 at step 500, about the same as the baseline's 2.1691, so early stopping would have done as well. No checkpoint was saved at step 500.

### Task 2: Training recipe (FineWeb, 2 seeds)

Model: width 256, 4 layers, 4 heads, GELU, 16.384M tokens per run.

| Recipe | Seed 1337 | Seed 42 | Mean bpb | SD | Paired change vs previous |
|---|---:|---:|---:|---:|---:|
| Textbook GPT | 2.5065 | 2.5039 | 2.5052 | 0.0019 | |
| + RMSNorm, RoPE, no bias | 2.1408 | 2.1447 | 2.1428 | 0.0028 | -0.3625 |
| + WSD schedule (AdamW) | 2.0670 | 2.0674 | 2.0672 | 0.0003 | -0.0756 |
| + Muon (under WSD) | 1.8277 | 1.8240 | **1.8259** | 0.0026 | -0.2413 |

Total improvement over the textbook baseline: **0.6793 bpb**. Both seeds improved in every step. WSD with AdamW is the control that separates the schedule from the optimizer.

Things to keep in mind when reading this table:

- The textbook baseline was not LR-tuned, and its gap to RMSNorm/RoPE (-0.3625) is much larger than the tutorial's 0.046, which used a bigger model and 49M tokens.
- Doubling the cosine LR on the RMSNorm/RoPE model (0.001 to 0.002) gives 2.0740, a gain of 0.0688. That is 91% of the WSD gain, so the schedule effect is not cleanly separated from effective learning rate.
- The Muon arm changes optimizer and learning rates together (`lr=0.003`, `matrix_lr=0.02`), so it is a recipe comparison, not a pure optimizer ablation.

### Task 3: Model scaling (FineWeb, 16.384M tokens, 1 seed)

| Model | Non-embedding params | Total params | Est. PFLOPs | Final bpb |
|---|---:|---:|---:|---:|
| 128 x 2 | 393,856 | 524,928 | 0.052 | 2.2580 |
| 192 x 3 | 1,328,448 | 1,525,056 | 0.150 | 2.1388 |
| 256 x 4 | 3,148,032 | 3,410,176 | 0.335 | 2.0670 |
| 384 x 6 | 10,621,824 | 11,015,040 | 1.083 | 1.9898 |

**Does it flatten?** Gains per doubling of non-embedding parameters shrink: **0.068, 0.058, 0.044** bpb. That is gradual flattening with no clear plateau. All sizes share LR 0.001, so the largest model may be under-tuned.

FLOPs are estimated as 6 x total parameters x tokens, not measured.

**2x model or 2x tokens?**

| Option | Tokens | Est. PFLOPs | Tokens per parameter | Final bpb |
|---|---:|---:|---:|---:|
| 192 x 3 (baseline) | 16.384M | 0.150 | 10.7 | 2.1388 |
| 256 x 4 (larger model) | 16.384M | 0.335 | 4.8 | 2.0670 |
| 192 x 3, 2x tokens | 32.768M | 0.300 | 21.5 | **1.9980** |

Doubling tokens beats the larger model by 0.0690 bpb while using about 10.6% less estimated compute.

**Muon follow-up (2 seeds, matched compute):**

| Model | Steps | Tokens | Est. PFLOPs | Mean bpb |
|---|---:|---:|---:|---:|
| 192 x 3 | 1,000 | 16.384M | 0.150 | 1.9065 |
| 192 x 3 | 2,000 | 32.768M | 0.300 | 1.8098 |
| 192 x 3 | 2,236 | 36.635M | 0.335 | **1.7953** |
| 256 x 4 | 1,000 | 16.384M | 0.335 | 1.8259 |

At the same estimated compute (0.335 PFLOPs), the smaller model trained longer wins by 0.0306 bpb (paired change -0.0295 and -0.0317 per seed).

### Extra credit: SwiGLU vs GELU (FineWeb, 2 seeds)

The two MLPs are near parameter-matched: 3,410,176 (GELU) vs 3,408,128 (SwiGLU) total parameters, a 0.06% difference.

| Activation | LR | Steps | Mean bpb | SD |
|---|---:|---:|---:|---:|
| GELU | 0.001 | 1,000 | 2.1428 | 0.0028 |
| GELU | 0.002 | 1,000 | 2.0740 | 0.0016 |
| SwiGLU | 0.0005 | 1,000 | 2.1341 | 0.0043 |
| SwiGLU | 0.001 | 1,000 | 2.0506 | 0.0031 |
| SwiGLU | 0.002 | 1,000 | 2.0198 | 0.0103 |
| GELU | 0.001 | 2,000 | 1.9761 | 0.0004 |
| SwiGLU | 0.001 | 2,000 | 1.9331 | 0.0026 |

| Comparison | Mean difference (bpb) |
|---|---:|
| SwiGLU minus GELU, LR 0.001, 1k steps | -0.0922 |
| SwiGLU minus GELU, LR 0.002, 1k steps | -0.0542 |
| SwiGLU minus GELU, LR 0.001, 2k steps | -0.0430 |
| Doubling LR, GELU | -0.0688 |
| Doubling LR, SwiGLU | -0.0308 |

- SwiGLU leads at both learning rates tried, and the higher LR helps GELU more, so the benefit is not specific to SwiGLU.
- The lead shrinks with training. The periodic SwiGLU-minus-GELU gap goes from -0.104 at step 250 to -0.044 at step 2,000, with no crossover within 32.768M tokens. The tutorial's reversal at about 49M tokens was not tested.
- Neither architecture's LR optimum is bracketed: both still improve at 0.002.

## Limitations

- Two seeds per configuration, so seed spread is descriptive only. No significance claims are made. Tokenizer and scaling results use one seed.
- Both seeds see the same token order (sequential sampler), so seed variation covers initialization, not data order.
- Muon and the recipe ladder run at fixed learning rates, so optimizer, schedule and LR effects are partly bundled.
- Scaling results use one LR for all sizes.
- Runs were launched from a dirty working tree, and some configs contain machine-specific paths. The report records the commit used for the published snapshot.

## Repository structure

```text
llm-from-scratch-hw2/
├── configs/                 # Experiment configurations
├── scripts/                 # Training and analysis automation
├── task1_tokenizers/        # Tokenizer results and figures
├── task2_training_recipe/   # Training recipes and SwiGLU experiments
├── task3_scaling/           # Model and compute-scaling experiments
├── figures/                 # Consolidated report figures
├── analysis/                # Statistical and supporting analyses
├── report/                  # Final research report
└── README.md
```

## Setup

Clone the instructor's framework:

```bash
git clone https://github.com/lkk688/DeepDataMiningLearning.git
```

Follow the environment and dataset setup in the [`nanolm` tutorial](https://github.com/lkk688/DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/TUTORIAL_nanolm.md), then clone this repository separately.

The scripts use the instructor's `nanolm` code and its prepared datasets. Datasets and model checkpoints are not included here.

## Running the experiments

```bash
python scripts/run_hw2.py --phase check      # validate configs
python scripts/run_hw2.py --phase status     # show finished and pending runs
python scripts/run_hw2.py --phase analyze    # regenerate tables and figures
```

SwiGLU study and statistics:

```bash
python scripts/run_swiglu_extra.py --phase status
python scripts/run_swiglu_extra.py --phase analyze
python scripts/analyze_swiglu_statistics.py
```

Sweep configs record absolute paths from the original machine. Adjust the data and code paths before rerunning elsewhere.

## Final report

**[Read the full HW2 report](report/HW2_Final_40_Run_Report.md)**

It covers methodology, complete results, learning curves, statistical interpretation, the scaling analysis, extra-credit findings and limitations.

## References

- [DeepDataMiningLearning (instructor repository)](https://github.com/lkk688/DeepDataMiningLearning)
- [NanoLM Homework 2 tutorial](https://github.com/lkk688/DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/TUTORIAL_nanolm.md)

## Author

Mohit Manoj Barade, San José State University, Fall 2026
