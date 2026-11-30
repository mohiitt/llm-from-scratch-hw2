# Language Models from Scratch — Homework 2

**Tokenization, LLM Pre-training Recipes, Model Scaling, and SwiGLU Experiments**

A reproducible experimental study of small language models built using PyTorch and the [`nanolm` framework](https://github.com/lkk688/DeepDataMiningLearning).

Developed for the Language Models from Scratch coursework at San José State University (Fall 2026).

## Project Overview

This project investigates how tokenization, architecture choices, optimization algorithms, and training-compute allocation influence language-model performance.

The study includes **40 completed training runs**, covering three mandatory homework tasks and additional experiments investigating Muon optimization and SwiGLU activation.

All experiments were conducted on an Apple M4 MacBook Air using PyTorch MPS and FP32 precision.

Performance is evaluated using **validation bits per byte (bpb)**, where lower values indicate better predictive performance.

## Experiments and Results

### Task 1 — Tokenizer Comparison

Evaluated eight tokenization strategies on Tiny Shakespeare, including character, byte, word-level, SentencePiece BPE, SentencePiece Unigram, and GPT-2 BPE tokenizers.

- Best final tokenizer: **Word-2048 — 2.0814 bpb**
- Identified substantial overfitting in the GPT-2 BPE configuration.
- Increasing dropout from 0.10 to 0.30 improved final GPT-2 BPE validation bpb from 2.9321 to 2.3541.

### Task 2 — Training Recipe Comparison

Compared four GPT training recipes on FineWeb, using two seeds per configuration.

The experiments covered textbook GPT training, RMSNorm/RoPE architectural changes, WSD scheduling, and Muon optimization.

**Best tested recipe:** WSD + Muon, with a mean validation bpb of **1.8259**.

The recipe comparisons include controlled configurations, learning curves, and seed-paired evaluations. Optimizer comparisons are interpreted with their learning-rate differences in mind.

### Task 3 — Model Scaling

Studied four model sizes and additional token-budget controls to investigate the trade-off between model capacity and training duration.

A follow-up Muon experiment found that training a smaller model longer achieved **1.7953 bpb**, compared with **1.8259 bpb** for a larger model at approximately matched estimated training FLOPs.

These results emphasize the importance of compute allocation rather than model size alone.

### Extra Credit — SwiGLU Investigation

Compared GELU and SwiGLU under matched architectures, learning rates, and training budgets.

Key findings:

- SwiGLU outperformed GELU at learning rates of 0.001 and 0.002 in the tested 1,000-step configurations.
- Increasing the learning rate improved both architectures; the benefit was not unique to SwiGLU.
- At 2,000 steps, SwiGLU remained ahead of GELU, although its advantage narrowed.
- No performance crossover was observed within 32.768 million training tokens.

The analysis includes individual seed results, paired differences, and learning-curve comparisons. Statistical inference is treated as exploratory because only two seeds were evaluated per configuration.

## Repository Structure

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

Follow the instructor's environment and dataset setup instructions in the [`nanolm` tutorial](https://github.com/lkk688/DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/TUTORIAL_nanolm.md).

Clone this experiment repository separately.

The experiment scripts use the instructor's `nanolm` implementation and its prepared datasets. The original datasets and model checkpoints are not included in this repository.

## Running the Experiments

After configuring the Python environment and dataset paths:

```bash
python scripts/run_hw2.py --phase check
python scripts/run_hw2.py --phase status
```

To regenerate the main experiment analyses:

```bash
python scripts/run_hw2.py --phase analyze
```

For the SwiGLU study:

```bash
python scripts/run_swiglu_extra.py --phase status
python scripts/run_swiglu_extra.py --phase analyze
```

To regenerate the statistical analysis:

```bash
python scripts/analyze_swiglu_statistics.py
```

The original experiments used specific sweep configurations, seeds, and locally cached datasets. Refer to the configuration files and final report for complete reproducibility details.

## Final Report

**[Read the complete HW2 research report](report/HW2_Final_40_Run_Report.md)**

The report includes experimental methodology, complete results, learning curves, statistical interpretation, model-scaling analysis, extra-credit findings, and study limitations.

## References

- [DeepDataMiningLearning — Instructor Repository](https://github.com/lkk688/DeepDataMiningLearning)
- [NanoLM Homework 2 Tutorial](https://github.com/lkk688/DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/TUTORIAL_nanolm.md)

## Author

Mohit Manoj Barade  
San José State University  
Fall 2026
