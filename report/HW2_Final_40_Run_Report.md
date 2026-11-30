# Language Models from Scratch: Homework 2

## Tokenizers, Web-Text Pre-training, and Model Scaling

**Mohit Manoj Barade | San José State University | Language Models from Scratch — Homework 2 | November 2026**

**Code repository:** [ADD PUBLIC GITHUB REPOSITORY URL HERE]  
**Hardware:** Apple M4 MacBook Air; PyTorch MPS, FP32, no compilation.  
**Experiment set:** 40 completed training runs: 22 mandatory, six Muon compute controls, ten new SwiGLU experiments, and two GELU high-learning-rate controls. All results are reported with explicit budget and seed limitations.



# Abstract and executive summary

This study evaluates text tokenization, staged pre-training recipes, model-versus-data compute allocation, and the optional SwiGLU activation study using a matched learning-rate control. Eight tokenizer variants and one dropout intervention were trained on Tiny Shakespeare. Four FineWeb training recipes were each evaluated at two matched initialization seeds. Four model sizes and one double-token control tested scaling under explicitly accounted training budgets. **All 40 completed runs** were analyzed in bits per byte (bpb; lower is better): 22 mandatory, six Muon follow-ups, ten additional SwiGLU-study runs, and two higher-LR GELU controls.

The best final tokenizer result was **Word-2048 at 2.0814 bpb**. GPT-2 BPE showed the largest late-training deterioration (best 2.1691; final 2.9321 bpb); increasing dropout from 0.10 to 0.30 improved its final score to **2.3541 bpb**. On FineWeb, **the RMSNorm/RoPE/no-bias bundle showed the largest observed recipe step** (-0.3625 paired mean bpb), with raw logs confirming slower yet stable textbook convergence, while the strongest tested final recipe, **WSD + Muon**, reached **1.8259 mean bpb**. For the original AdamW scaling study, doubling training tokens on the 192 x 3 model reached **1.9980 bpb**, better than the 256 x 4 model's **2.0670 bpb** at lower estimated compute; the two-seed Muon follow-up reproduced this direction with a strictly matched estimated-compute control.

At matched architecture dimensions and LR 0.001, SwiGLU improves over GELU by 0.0922 bpb at 16.384M tokens and 0.0430 bpb at 32.768M tokens. At matched LR 0.002 and 16.384M tokens, SwiGLU leads by 0.0542 bpb; higher LR also helps GELU, so its benefit is not unique to SwiGLU. The two-seed gap shrinks with training but no crossover occurs by 32.768M tokens. The main interpretation remains budget-dependent: equal token counts do not imply equal text exposure across tokenizers, and compute-matched model-versus-data comparisons are more informative than model size alone. A two-seed Muon follow-up compared 192 x 3 models trained with 16.384M, 32.768M and 36.635M tokens against the existing 256 x 4 baseline. At nearly identical estimated FLOPs (0.335 PFLOPs), training the smaller model longer won by 0.0306 bpb (1.7953 versus 1.8259). Raw logs confirm the textbook baseline continued learning and did not crash; it converged more slowly. Muon recipe gains still combine optimizer and learning-rate changes.

## Study overview

| Study | Training data | Design | Measured evidence |
| --- | --- | --- | --- |
| Task 1 - tokenizers | Tiny Shakespeare | 8 tokenizers x 1 seed + 1 dropout fix | Best/final bpb, equivalent passes, curves |
| Task 2 - recipe | FineWeb SP-1024 | 4 arms x 2 seeds; 16.384M tokens/run | Mean/SD, paired differences, curves |
| Task 3 - scaling | FineWeb SP-1024 | 4 sizes at fixed 16.384M + 1 double-token arm | Parameters, estimated FLOPs, bpb |
| Muon compute follow-up | FineWeb SP-1024 | 3 small-model budgets x 2 seeds + 2 existing large-model seeds | Paired differences at matched estimated FLOPs |
| SwiGLU extra credit + GELU LR control | FineWeb SP-1024 | 7 conditions x 2 seeds, reusing the 2 GELU mandatory runs | LR 0.0005 / 0.001 / 0.002; 1k/2k token budgets; paired deltas and learning curves |

## Metric and interpretation

A tokenizer-specific per-token cross-entropy is expressed in nats/token, so the denominator changes when different algorithms segment the same text. Bits per byte normalizes total held-out predictive surprisal by the number of UTF-8 bytes:

$$
\mathrm{bpb}=\frac{1}{B}\sum_{t=1}^{N}-\log_2 p(x_t\mid x_{<t})
=\frac{\mathcal{L}}{\ln 2}\frac{N}{B},
$$

where $B$ is the held-out text's byte count, $N$ its encoded token count, and $\mathcal{L}$ is mean token cross-entropy in nats. **All cross-tokenizer comparisons use bpb, not loss/token or perplexity.** The corresponding within-tokenizer FineWeb comparisons also use bpb. Since validation sizes differ between the Tiny Shakespeare and FineWeb studies, bpb should not be interpreted as a controlled cross-dataset ranking.

## Reproducibility and control conditions

The experiment specification disables time-based cutoffs and checkpoint saving, allowing configured optimizer steps to finish. The FineWeb studies use 1,000 steps x (16 batch) x (512 sequence) x (2 accumulation) = **16,384,000 sampled tokens per standard run**. Tokenizer runs use 2,000 steps x (32 effective batch) x (256 sequence) = **16,384,000 sampled tokens**. The GPT-2 tokenizer uses batch 8 x accumulation 4 to retain the same effective batch size. The double-token scaling control and the 2,000-step GELU/SwiGLU budget controls each use **32,768,000 tokens**; the 2,236-step Muon follow-up uses approximately **36.635M tokens**.

FineWeb final validation covers a shared **2,097,152-token window**; intermediate curves use **262,144 tokens**. Periodic points should therefore be read as trends, not directly subtracted from final scores. All FineWeb arms use the same sequential data sampler, meaning the two seeds see the same tokens in the same order; their pairing mainly captures initialization and other stochastic training variation, not independently shuffled data streams.

**Recorded training time (all 40 `metrics.json` files):** 22 mandatory runs **359.9 min**, six additional Muon controls **97.7 min**, ten new SwiGLU runs **142.7 min**, and two GELU LR 0.002 controls **30.0 min**. Total **630.3 minutes (10 h 30 min)** of recorded model training. These sums exclude final evaluation, plotting, setup and pauses; the complete research effort substantially exceeds the assignment's 4-6-hour suggested laptop budget. The runs were executed on MPS/FP32 without compilation. Recorded `meta.json` files reference a prior git revision with a **dirty working tree**; the old hash is historical run metadata and must not be presented as an exact reproducible clean source snapshot. The source/config files should be committed and linked before submission; several configs contain machine-local absolute paths.



# Task 1 - Tokenizer study and an overfitting intervention

## Research question and protocol

How does tokenization affect validation predictive quality at the same sampled-token budget, and can stronger regularization improve an overfitting large-vocabulary tokenizer? Eight variants of the professor's laptop tokenizer experiment were trained on Tiny Shakespeare for 2,000 steps, using seed **1337** and an effective batch of 32 x 256 tokens. A periodic full-validation score was recorded every 250 steps. The selected overfitting candidate was then rerun with a single regularization change.

This is a **controlled sampled-token comparison**, not an equal-byte, equal-parameter, or equal-FLOP comparison. Vocabulary and embedding/output sizes vary (roughly **3.16M to 16.01M total parameters**) and the fraction of each tokenized corpus sampled varies. "Equivalent passes" below means 16.384M sampled tokens divided by encoded training-corpus tokens; the sampler draws random text windows, so the ratio does not signify literal ordered epochs.

## Full tokenizer results

| Tokenizer | Vocab | Best bpb | Best step | Final bpb | Eq. passes | Final - best |
| --- | --- | --- | --- | --- | --- | --- |
| Character | 65 | 2.1072 | 1750 | 2.1165 | 16.32 | 0.0094 |
| Byte | 256 | 2.1086 | 1750 | 2.1096 | 16.32 | 0.0009 |
| Word (2,048) | 2,048 | 2.0306 | 1250 | 2.0814 | 29.22 | 0.0508 |
| Word (8,192) | 8,192 | 2.1065 | 750 | 2.3066 | 36.64 | 0.2001 |
| SP BPE (512) | 512 | 2.1134 | 1250 | 2.1547 | 29.30 | 0.0414 |
| SP BPE (2,048) | 2,048 | 2.1106 | 500 | 2.3766 | 43.42 | 0.2660 |
| SP Unigram (2,048) | 2,048 | 2.1087 | 750 | 2.3278 | 41.97 | 0.2191 |
| GPT-2 BPE (50,257) | 50,257 | 2.1691 | 500 | 2.9321 | 54.26 | 0.7629 |

**Result:** Word-2048 has the lowest **final** validation bpb (**2.0814**), while its best periodic validation bpb was **2.0306** at step 1250. Byte and character tokenization were stable late in training (final-minus-best 0.0009 and 0.0094 bpb). The large-vocabulary models tended to deteriorate more after their early minima; GPT-2 BPE was the clearest example, with a **0.7629 bpb** best-to-final gap.

![Figure 1. Best periodic versus final validation bpb for eight tokenizers. Lower is better.](../figures/tokenizer_best_vs_final.png){width=6.4in}

![Figure 2. Periodic full-validation learning curves across tokenizer variants.](../figures/tokenizer_curves.png){width=6.4in}

## Testing stronger dropout on GPT-2 BPE

The baseline GPT-2 BPE model used **50,257 vocabulary items**, **16,011,776 parameters**, **16.384M sampled tokens**, and **0.10 dropout**. Its periodic minimum was **2.1691 bpb at step 500**; by step 2,000 it reached **2.9321 bpb**. This pronounced increase in held-out bpb over continued training is consistent with overfitting under the chosen exposure and model size.

The intervention increased **model dropout to 0.30**, keeping the tokenizer, seed, architecture, effective batch, optimizer configuration and 2,000-step budget fixed. The final score improved to **2.3541 bpb**, an absolute reduction of **0.5779 bpb** (**19.7%** relative to the baseline final bpb). Stronger dropout was a **partial fix**: its final score of **2.3541** still trails the baseline model's **2.1691 periodic best at step 500**. The raw evaluation log resolves the dropout run's best periodic score: **2.1639 bpb at step 500**, slightly better than the baseline's **2.1691 at step 500**. Thus, dropout offered little improvement to the best observed score but substantially reduced the final overfitting gap (from **0.7629** to **0.1903 bpb**).

| GPT-2 BPE arm | Dropout | Final bpb | Change vs. baseline |
| --- | --- | --- | --- |
| Original | 0.10 | 2.9321 | Reference |
| Regularized | 0.30 | 2.3541 | -0.5779 (improved) |

## Interpretation and caveats

The result supports the narrow conclusion that stronger dropout substantially reduced the final held-out bpb of this GPT-2 tokenizer configuration. It does **not** establish that GPT-2 BPE is inherently worse than smaller tokenizers under all budgets. Its parameter count, data exposure and vocabulary are all different. The best-to-final gap increases with equivalent exposure: approximately **0.001-0.009 bpb at 16 passes**, **0.041-0.051 at 29 passes**, **0.200-0.266 at 37-43 passes**, and **0.763 at 54 passes**. This is an association, not proof that exposure alone caused the gap: vocabulary size and parameter count also change. A hypothetical early stop at step 500 would outperform the dropout run's final score; no step-500 checkpoint was saved. Smaller embeddings or more training text are useful additional tests.

**Answer to the tokenizer question:** Per-token loss cannot fairly compare tokenizers because one character token and one multi-character BPE token represent different quantities of text. A lower loss per token can simply reflect a different unit of prediction. bpb sums surprisal over an identical held-out byte stream and divides by its common UTF-8 byte count, making the scale meaningful across tokenizers.


# Task 2 - Pre-training recipe on FineWeb

## Research question and design

What is the measured gain from moving from a textbook GPT to modern architecture and optimization components at a fixed web-text token budget? Four arms were each trained with **two seeds (1337, 42)** on FineWeb SP-1024. Every arm used **model width 256, four Transformer layers, four heads, GELU activations, and 16.384M training tokens**. The final evaluations used the same 2.097M-token validation window.

The staged comparison was: (1) textbook GPT with LayerNorm, learned position embeddings and biases, AdamW and cosine decay; (2) RMSNorm, rotary positional embeddings and no biases, keeping AdamW/cosine; (3) the same architecture with **warmup-stable-decay (WSD)** and AdamW; and (4) the same architecture and WSD schedule with the **Muon optimizer configuration**. All four mandatory recipe arms used GELU so the scheduled optimizer study does not mix activation changes. SwiGLU is evaluated separately in the **completed extra-credit ablation** below.

Every recipe used a cosine or WSD minimum learning-rate fraction of **0.0**; that differs from the professor's default cosine floor of 0.1. In addition, the Muon configuration uses `train.lr=0.003`, `train.embed_lr=0.003`, and `train.matrix_lr=0.02`, whereas the AdamW arms use `train.lr=0.001` and `train.embed_lr=0.0`. Thus, the schedule-control arm helps compare WSD against cosine, but **the Muon-vs-AdamW difference includes optimizer-specific learning-rate and embedding-update choices**. It should be labeled a *Muon recipe* comparison rather than a pure one-variable optimizer ablation.

## Final validation performance

| Recipe | Seed 1337 | Seed 42 | Mean bpb | SD | Parameters |
| --- | --- | --- | --- | --- | --- |
| Textbook GPT | 2.5065 | 2.5039 | 2.5052 | 0.0019 | 3,683,840 |
| RMSNorm + RoPE | 2.1408 | 2.1447 | 2.1428 | 0.0028 | 3,410,176 |
| WSD + AdamW | 2.0670 | 2.0674 | 2.0672 | 0.0003 | 3,410,176 |
| WSD + Muon | 1.8277 | 1.8240 | 1.8259 | 0.0026 | 3,410,176 |

SD is the sample standard deviation across the two seeds, not a confidence interval. The textbook configuration has **3,683,840 parameters** versus **3,410,176** for the RMSNorm/RoPE and later arms, because the architecture and bias choices differ. The table therefore represents the **bundled architecture change**, not an isolated effect of RMSNorm alone.

## Seed-paired comparisons

The following values are calculated as **variant minus preceding control** at the *same seed*. Negative bpb means the variant improved validation performance.

| Controlled comparison | Delta (1337) | Delta (42) | Mean delta bpb |
| --- | --- | --- | --- |
| RMSNorm + RoPE vs textbook | -0.3657 | -0.3592 | -0.3625 |
| WSD vs cosine, both AdamW | -0.0738 | -0.0773 | -0.0756 |
| Muon vs AdamW, both WSD | -0.2393 | -0.2434 | -0.2413 |

The **largest observed step** was textbook GPT -> RMSNorm/RoPE/no-bias, at **-0.3625 mean bpb**, but its magnitude warrants a textbook-baseline stability audit. WSD at fixed AdamW gave a further **-0.0756 bpb**. Moving from WSD+AdamW to WSD+Muon *and its specified learning-rate settings* yielded **-0.2413 bpb**. Every paired comparison had the improving sign for **both seeds**. The best overall arm was **WSD+Muon (1.8259 mean bpb)**, **0.6793 bpb lower than textbook GPT**.

![Figure 3. FineWeb recipe learning curves (periodic validation); shaded bands show variation between the two seeds.](../figures/recipe_learning_curves.png){width=6.2in}

![Supplementary recipe summary. Final bpb means with individual seed points and SD whiskers (n=2 per arm).](../figures/recipe_summary_seed_points.png){width=5.8in}

A direct audit of both textbook `train_log.jsonl` and `eval_log.jsonl` files found **no NaNs, loss explosions or recorded training failures**. In seed 1337, logged training loss decreased from **6.4325 at step 50 to 4.2075 at step 1,000**. Periodic validation bpb improved continuously: **2.6397 (250), 2.5407 (500), 2.4861 (750), 2.4632 (1,000)**. Seed 42 showed nearly identical behavior. The rate of improvement slowed, but the run did **not** stall. The final full-validation score (2.5065) differs from the periodic 1,000-step score (2.4632) because the validation windows differ. The cosine schedule decayed the learning rate nearly to zero by the end; a lower-LR or longer-budget control is still needed before attributing the large bundle gain to architecture alone.

## Reproduction assessment and limits

The **ordering of recipe improvements did not reproduce** the tutorial's 49M-token experiment: RMSNorm/RoPE/no-bias improved bpb by **0.3625** here versus **0.046** in the tutorial, where optimization changes had larger effects. The raw logs verify slower textbook convergence without instability or a failed run, but a different training budget or LR could change the magnitude of this architecture-bundle gain. No included mandatory recipe transition worsened final performance. The separate SwiGLU extra-credit study **was completed** and is discussed below. It is not combined with the four-arm mandatory recipe sequence because the architecture/learning-rate hypotheses are distinct.

Two seeds offer only limited information about variation. FineWeb sampling was sequential across both seeds, so paired differences do not quantify sensitivity to alternative dataset orders. The comparisons show reproducible *direction within these two seeds*, not statistical certainty about all runs, budgets or datasets.

**Answer to the recipe question:** The largest observed step was the RMSNorm/RoPE/no-bias bundle (**-0.3625 mean bpb**); the baseline logs show slow but stable convergence, so this budget-specific improvement should not be interpreted as an intrinsic advantage of any single architectural component. The tutorial's **relative magnitude and ranking of gains** did not reproduce at our shorter budget: the professor reported a 0.046 bpb architecture improvement versus 0.3625 here. Muon achieved the best absolute bpb (**1.8259**) as a combined optimizer-and-learning-rate recipe. The separately controlled SwiGLU test found local improvements over GELU at LR 0.001 and 0.002, unlike the tutorial's 49M-token SwiGLU result, although an eventual crossover at 49M tokens remains untested.



# Extra credit - SwiGLU learning rate and token-budget investigation

## Hypotheses and controlled design

The tutorial reports that SwiGLU initially learned faster than GELU but lost its advantage by approximately 49M tokens in a larger 6-layer setting: **1.786 bpb for SwiGLU vs 1.744 bpb for its preceding RMSNorm/RoPE GELU arm**, a +0.042 disadvantage. Halving the tutorial SwiGLU learning rate made its result worse (1.814 bpb). This extra-credit study asks whether a different learning rate or token budget explains the local activation comparison; its smaller **4-layer, width-256** model and shorter training run do not reproduce the tutorial conditions exactly [1].

All seven observed conditions use **AdamW, cosine decay, RMSNorm, RoPE, no biases**, equal batches, and the same sequential FineWeb shard order. Standard settings are 1,000 steps x 16,384 tokens/step (**16.384M tokens**); extended conditions use 2,000 steps (**32.768M tokens**) and the same schedule *family*, extended over more steps. The required GELU baseline at LR 0.001 was reused rather than rerun. **Ten new extra-credit runs** cover the SwiGLU 1k baseline, half-LR, double-LR, and the 2k SwiGLU/GELU controls (five conditions x two seeds). **Two additional GELU LR 0.002 runs** bring the total newly trained extra-credit/control experiments to 12, alongside the two reused mandatory GELU LR 0.001 runs. Each selected comparison changes one control variable: `model.mlp`, `train.lr`, or `train.max_steps`.

GELU has **3,410,176 total parameters** (**3,148,032 non-embedding**), while SwiGLU has **3,408,128 total** (**3,145,984 non-embedding**). Their difference is **2,048 parameters, 0.06%** of GELU; the comparison is near parameter-matched but is not an exactly equal-FLOP or equal-parameter experiment.

## Final results: mean, sample SD, and both seeds

| Configuration | 1337 bpb | 42 bpb | Mean +/- SD bpb | Trained tokens |
| --- | ---: | ---: | ---: | ---: |
| GELU, LR 0.001, 1k steps | 2.1408 | 2.1447 | 2.1428 +/- 0.0028 | 16.384M |
| GELU, LR 0.002, 1k steps | 2.0729 | 2.0751 | 2.0740 +/- 0.0016 | 16.384M |
| SwiGLU, LR 0.0005, 1k steps | 2.1372 | 2.1311 | 2.1341 +/- 0.0043 | 16.384M |
| SwiGLU, LR 0.001, 1k steps | 2.0528 | 2.0484 | 2.0506 +/- 0.0031 | 16.384M |
| SwiGLU, LR 0.002, 1k steps | 2.0125 | 2.0271 | 2.0198 +/- 0.0103 | 16.384M |
| GELU, LR 0.001, 2k steps | 1.9759 | 1.9764 | 1.9761 +/- 0.0004 | 32.768M |
| SwiGLU, LR 0.001, 2k steps | 1.9350 | 1.9313 | 1.9331 +/- 0.0026 | 32.768M |

The high-LR SwiGLU arm has the largest sample SD (**0.0103 bpb**); its improvement over baseline is directionally consistent but not a precise population-level estimate. Error bars in the figures represent **sample SD, n=2**, and individual seed points are shown so between-seed variation remains visible.

![Figure 7. Learning-rate comparison at 16.384M tokens. Two seed points, group means, and SD whiskers (n=2) on a logarithmic learning-rate axis; GELU at LR 0.0005 was not tested.](../figures/swiglu_lr_seed_points.png){width=6.1in}

## Matched-learning-rate control and paired differences

A same-LR GELU control was added at **0.002** because observing a SwiGLU gain alone cannot show whether the gain is activation-specific. Doubling the learning rate improves **GELU by 0.0688 bpb** and **SwiGLU by 0.0308 bpb**, respectively. Both seeds show GELU gaining more. Therefore the data do **not** support a claim that higher LR uniquely benefits SwiGLU. However, SwiGLU retains the better final bpb at **both shared tested learning rates** (0.001 and 0.002). Neither architecture's LR optimum is bracketed: both curves still improve at 0.002, the top of the tested shared grid.

| Seed-paired comparison (variant minus control) | Delta 1337 | Delta 42 | Mean delta |
| --- | ---: | ---: | ---: |
| SwiGLU - GELU, LR 0.001, 1k | -0.0881 | -0.0964 | -0.0922 |
| SwiGLU - GELU, LR 0.002, 1k | -0.0604 | -0.0481 | -0.0542 |
| SwiGLU LR 0.0005 - 0.001, 1k | +0.0844 | +0.0827 | +0.0836 |
| SwiGLU LR 0.002 - 0.001, 1k | -0.0403 | -0.0213 | -0.0308 |
| GELU LR 0.002 - 0.001, 1k | -0.0679 | -0.0696 | -0.0688 |
| Difference in LR benefits (SwiGLU minus GELU) | +0.0276 | +0.0483 | +0.0380 |

*Negative bpb deltas denote improvements. Both seeds have the same sign in every listed comparison. The interaction indicates the direction of relative LR sensitivity observed in these seeds, not an established architecture-wide difference.*

## Double-token comparison and the tutorial's partial pattern

At matched LR 0.001, increasing training from 1,000 to 2,000 steps improves **GELU from 2.1428 to 1.9761** (-0.1666 bpb) and **SwiGLU from 2.0506 to 1.9331** (-0.1174 bpb). SwiGLU's advantage therefore narrows from **0.0922 to 0.0430 bpb**. Both seeds agree on the sign of the gains and the continued SwiGLU lead.

| Paired budget comparison | Delta 1337 | Delta 42 | Mean delta |
| --- | ---: | ---: | ---: |
| GELU, 2k - 1k steps | -0.1649 | -0.1683 | -0.1666 |
| SwiGLU, 2k - 1k steps | -0.1177 | -0.1171 | -0.1174 |
| SwiGLU - GELU at 2k | -0.0409 | -0.0451 | -0.0430 |

![Figure 8. GELU and SwiGLU token-budget comparison: final validation bpb for 1k and 2k steps, individual seed points and mean +/- SD whiskers (n=2).](../figures/swiglu_budget_seed_points.png){width=6.1in}

The **periodic validation curves** show the tutorial's *initial advantage that later shrinks* but do **not** show its reversal within our observed **32.768M-token** budget. The mean periodic SwiGLU-minus-GELU gap is **-0.1044 at step 250**, **-0.0595 at 1,000**, **-0.0470 at 1,500**, and **-0.0443 at 2,000**; it remains negative at every logged step for both seeds. A crossover at the tutorial's **approximately 49M tokens** remains untested. The periodic validation set is smaller than the final evaluation set, so the periodic -0.0443 gap and final -0.0430 gap should not be described as the same measurement.

![Figure 9. Mean and seed-wise SwiGLU-minus-GELU periodic bpb gap during the 2,000-step runs. Negative means SwiGLU is better; no crossover by 32.768M tokens.](../figures/swiglu_gelu_gap_2k.png){width=6.1in}

## Statistical presentation and interpretation

The statistical add-on computes paired two-sided t-tests and exploratory p-values, but **n=2 implies one degree of freedom**; apparent significance can be driven by exceptionally small within-pair spread. Consequently, this report **does not classify any result as statistically significant** and does not rely on p-value thresholds or unstable Cohen's dz values. Instead, it reports exact seed-wise deltas, their two-seed means, observable spread, and whether both seeds agree in sign. The exploratory p-values remain in the companion CSVs with binary significance flags removed.

The experiments do not establish whether the two architectures achieve the same performance after separately optimized LRs, whether either LR optimum lies above 0.002, or whether the tutorial's 49M-token crossover would eventually occur. The extended-budget arms also change how the cosine schedule evolves through training, so the comparison is a complete longer-budget *recipe*, not an isolated exposure-only experiment.

**Extra-credit conclusion:** at **LR 0.001 and 0.002**, and for **16.384M** tokens, SwiGLU performs better than GELU in both observed seeds. At **LR 0.001 and 32.768M** tokens, SwiGLU still leads but by less; the tutorial's late reversal has **not** been tested at comparable token budget. The GELU LR 0.002 control shows that an increased learning rate improves GELU as well, preventing a misleading architecture-specific LR claim.


# Task 3 - Model scaling and the model-versus-data trade-off

## Research question and protocol

How does validation bpb change as width and depth increase under a fixed training-token budget, and is a larger model or additional tokens more useful with limited compute? Four RMSNorm/RoPE/GELU GPT variants were trained on FineWeb with **WSD+AdamW**, seed **1337**, 1,000 steps and **16.384M tokens each**. A fifth run reused the **192 x 3** model at **2,000 steps / 32.768M tokens**.

All model sizes used a shared **learning rate of 0.001**; no per-size tuning is included in this evidence. Non-embedding parameter counts exclude token embeddings; training compute is estimated using `6 x total parameters x sampled training tokens`, not GPU-measured FLOPs. Because the budget is held in *tokens*, larger models consume more training compute.

## Fixed-token model scaling results

| Width x layers | Heads | Non-embed params | Total params | Tokens (M) | Est. PFLOPs | Final bpb |
| --- | --- | --- | --- | --- | --- | --- |
| 128 x 2 | 4 | 393,856 | 524,928 | 16.384 | 0.052 | 2.2580 |
| 192 x 3 | 4 | 1,328,448 | 1,525,056 | 16.384 | 0.150 | 2.1388 |
| 256 x 4 | 4 | 3,148,032 | 3,410,176 | 16.384 | 0.335 | 2.0670 |
| 384 x 6 | 6 | 10,621,824 | 11,015,040 | 16.384 | 1.083 | 1.9898 |

At this token budget, validation bpb improved monotonically from **2.2580** for the 128 x 2 model to **1.9898** for the 384 x 6 model, a total reduction of **0.2682 bpb**. The gains between successive sizes were **0.1192**, **0.0718**, and **0.0772 bpb**, respectively. A better size-normalized diagnostic is the **bpb gain per doubling of non-embedding parameters**, computed as `(bpb_before - bpb_after) / log2(N_after / N_before)`. For 128x2 -> 192x3, 192x3 -> 256x4, and 256x4 -> 384x6, the gains are **0.068**, **0.058**, and **0.044 bpb per doubling**. This indicates gradual flattening, with no clear plateau.

![Figure 4. Fixed-token validation bpb versus non-embedding parameter count (four model sizes).](../figures/scaling_bpb_vs_params.png){width=6.4in}

![Figure 5. Validation bpb versus estimated training PFLOPs (logarithmic x-axis); the double-token run is shown separately.](../figures/scaling_bpb_vs_flops.png){width=6.4in}

The models improve throughout the tested range, but the gains per parameter doubling decline from **0.068 to 0.044 bpb**. They have not plateaued. The fixed **LR=0.001** may disadvantage the 384x6 model; the optional LR=0.0003 configuration is a useful test only once its run is complete. Estimated FLOPs are **6 x total parameters x sampled tokens**, not hardware utilization measurements.

## Direct budget choice: larger model or additional tokens?

| Option | Non-embed params | Tokens (M) | Est. PFLOPs | Final bpb |
| --- | --- | --- | --- | --- |
| Baseline 192 x 3 | 1,328,448 | 16.384 | 0.150 | 2.1388 |
| Larger 256 x 4 | 3,148,032 | 16.384 | 0.335 | 2.0670 |
| 192 x 3, 2x tokens | 1,328,448 | 32.768 | 0.300 | 1.9980 |

Relative to the 192 x 3 baseline, expanding to **256 x 4** gives **2.37x non-embedding parameters**, increases estimated training compute to **0.335 PFLOPs**, and improves bpb by **0.0718**. Keeping 192 x 3 and training on **2x the tokens** uses **0.300 PFLOPs** and improves bpb by **0.1408**. The double-token option finishes **0.0690 bpb better** than the larger-model option while consuming about **10.6% less estimated training compute**. The FineWeb sampler progresses sequentially through the available training shards rather than random-sampling each step; the 32.768M-token run is intended to process additional sequential data, although the archive does not independently prove the shard capacity or absence of wraparound. Using **total** parameters, the 192x3 double-token arm sees **21.5 tokens/parameter**, compared with **4.8** for 256x4. This is directionally consistent with the Chinchilla compute-allocation principle, although the often-cited 20:1 ratio is not guaranteed optimal for a 1-3M-parameter laptop model. On the tested local budget, **train the smaller model for longer**.

The larger model has **2.37x**, not precisely 2x, the non-embedding parameters; approximate FLOPs differ by about 10.6%, and doubling the number of steps stretches the WSD schedule. The largest 384 x 6 model attained slightly better bpb (**1.9898**) than the 2x-token 192 x 3 arm (**1.9980**), but used more than **3.6x** its estimated training FLOPs. The budget-normalized conclusion therefore still favors additional tokens for the compared options.

**Answer to the compute-allocation question:** Choose **2x training tokens** for the 192 x 3 model rather than expanding to 256 x 4 at the tested budget. Its 1.9980 bpb is better than 2.0670 bpb at roughly matched, and slightly lower, approximate training compute. The conclusion is specific to these FineWeb, optimizer, schedule and model-size settings; a larger sweep and learning-rate tuning could change the decision.



## Muon follow-up: matched-compute model versus token budget (six additional runs)

To test whether the AdamW conclusion extends to the strongest recipe, I trained the **192 x 3 RMSNorm/RoPE/GELU model with WSD + Muon** for 1,000, 2,000 and 2,236 steps, each at seeds 1337 and 42. The previously completed **256 x 4 WSD + Muon** runs at 1,000 steps provide the large-model control at both seeds. All runs use the same FineWeb shard, sequential sampler, batch 16, sequence 512, accumulation 2, and Muon hyperparameters (`matrix_lr=0.02`, `train.lr=0.003`, `embed_lr=0.003`). Thus the study changes only model size and number of training steps. Each step processes 16,384 sampled tokens.

| Muon configuration | Tokens (M) | Est. PFLOPs | Seed 1337 bpb | Seed 42 bpb | Mean bpb |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small 192 x 3, 1,000 steps | 16.384 | 0.150 | 1.9068 | 1.9063 | 1.9065 |
| Small 192 x 3, 2,000 steps | 32.768 | 0.300 | 1.8108 | 1.8089 | 1.8098 |
| Small 192 x 3, 2,236 steps | 36.635 | 0.335 | 1.7960 | 1.7945 | **1.7953** |
| Large 256 x 4, 1,000 steps | 16.384 | 0.335 | 1.8277 | 1.8240 | 1.8259 |

![Figure 6. Muon compute-allocation follow-up: two seed results at each estimated training-FLOP budget; means shown as larger markers.](../figures/muon_compute_verified.png){width=6.4in}

At **0.335 estimated PFLOPs**, the small 192 x 3 model trained for 2,236 steps achieved **1.7953 mean bpb**, compared with **1.8259** for 256 x 4 after 1,000 steps. The paired seed differences (small minus large) were **-0.0295** and **-0.0317**, averaging **-0.0306 bpb**. The 2,000-step small model already surpassed the larger model (mean **1.8098 vs 1.8259**, delta **-0.0160 bpb**) while using only **0.300 PFLOPs**, around **10.6% less** than the large model. The equal-compute case is particularly clean: estimated work differs by under **0.005%** according to `6 x total parameters x sampled tokens`.

The evidence supports the **train-longer choice under both AdamW and Muon** in these tested regimes. It does not establish a general optimum, because the small and large models receive different token budgets and WSD schedules; the FLOP calculation is an approximation rather than a hardware measurement, and both seeds share the sequential shard order. No new training is required to support the observed comparison.

# Consolidated answers to the three HW2 questions

1. **Why not compare loss per token across tokenizers?** Because token boundaries and the amount of text represented by each token differ. Bits per byte evaluates the same held-out text on a common byte denominator. For the tokenizer study, this is essential: a character, word, and GPT-2 BPE token are not equivalent units.

2. **Which recipe change mattered most, and what did not reproduce?** RMSNorm/RoPE/no-bias yielded the largest measured mandatory step (**-0.3625 mean bpb**) under a slow-but-stable textbook baseline; the tutorial reports only **-0.046** for this bundle at a different budget, so the relative magnitude/ranking was not reproduced. In extra credit, the tutorial's *early SwiGLU lead that shrinks* was observed but its subsequent reversal was **not observed by 32.768M tokens**. SwiGLU led GELU at both shared LRs (0.001 and 0.002); the tutorial's approximately 49M-token outcome was not directly tested. Muon is the best *recipe* here, but its optimizer and LR changes are bundled.

3. **2x model or 2x tokens?** Additional tokens in the tested compute allocation: 192x3 at **32.768M tokens** reached **1.9980 bpb / 0.300 estimated PFLOPs**; 256x4 at **16.384M tokens** reached **2.0670 bpb / 0.335 PFLOPs**. The respective tokens-per-total-parameter ratios are **21.5** and **4.8**. The completed two-seed, compute-matched Muon follow-up independently supports the same allocation choice: 192x3 on 36.635M tokens reached 1.7953 mean bpb at 0.335 PFLOPs versus 1.8259 for 256x4 on 16.384M tokens at 0.335 PFLOPs.

# Threats to validity and follow-up experiments

- **Tokenizer budget mismatch:** equal sampled tokens do not imply equal UTF-8 bytes or FLOPs, and learned embeddings/softmax weights scale with vocabulary. Equivalent passes range from **16.32 to 54.26**. Tokenizer results have only one seed.
- **Training vs. final evaluation windows:** the FineWeb learning curves use a 262,144-token periodic window; final results use a 2,097,152-token validation window. These should not be treated as identical point estimates.
- **Bundled architecture and optimizer changes:** the RMSNorm/RoPE arm also changes biases and parameter count. The Muon arm also changes `train.lr`, `train.embed_lr`, and `train.matrix_lr`; a matched hyperparameter study is needed to isolate the optimizer's contribution.
- **Two-seed precision:** standard deviations describe two observed results only; paired t-tests with df=1 are fragile. For the final report, emphasize seed-wise deltas, mean deltas and agreement in direction, not binary significance flags or very large standardized effect sizes. Both seeds share a sequential FineWeb token order. The SwiGLU 0.002 arm has unusually high observed sample SD of 0.0103 bpb.
- **Fixed LR in scaling:** a learning rate tuned on one size may be suboptimal on another. FLOPs are approximated as 6 x total parameters x tokens, not recorded device FLOPs. The scaling series uses one seed per size.
- **Reproducibility and provenance:** all 40 runs have archived resolved configs, metrics and evaluation logs; all observed training-log evidence is local. Git metadata record a dirty historical worktree, so commit final source/config files and do not claim that the old hash uniquely reproduces every historical run. Sweep YAMLs include machine-specific absolute data/code paths; users must adapt them to another installation. Sequential FineWeb shard sampling does not prove unique data exposure beyond 32.768M tokens.

**Future work:** tune the textbook baseline LR separately; bracket both GELU and SwiGLU LR optima beyond 0.002, potentially at 0.004; run both activations through 3,000 steps (approximately 49.15M tokens) if the tutorial's late crossover is to be tested directly. No additional training is required to support the descriptive 40-run conclusions.

# Reproducibility and sources

This study uses the `nanolm` implementation and the laptop-track FineWeb and Tiny Shakespeare recipes. The sweep YAML configurations, final-result tables, the six-run Muon follow-up, the two-seed SwiGLU studies, the GELU LR control, and **40 sets of resolved configs, metrics and run logs** were audited. To enable independent verification, the public HW2 repository should additionally contain each completed run's resolved `config.yaml`, `meta.json`, `metrics.json`, `train_log.jsonl`, and `eval_log.jsonl`. No raw model checkpoints or full downloaded datasets are required for the report repository.

**Code repository:** [ADD PUBLIC GITHUB REPOSITORY URL HERE — replace this placeholder before submission.]

**References**

[1] Liu, K. *Language Models from Scratch to Frontier: a hands-on course with nanolm.* [HW2 specification and §2.2.2 results](https://github.com/lkk688/DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/TUTORIAL_nanolm.md).

[2] Hoffmann, J., et al. (2022). *Training Compute-Optimal Large Language Models.* [arXiv:2203.15556](https://arxiv.org/abs/2203.15556).

