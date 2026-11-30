#!/usr/bin/env python3
"""Post-hoc HW2 statistical analysis. No training and no changes to existing runs.

Usage (from the HW2 repository):
    python scripts/analyze_swiglu_statistics.py
    python scripts/analyze_swiglu_statistics.py --root /path/to/LLM-from-scratch-HW2

Requires matplotlib. Uses the exact df=1 t distribution for two-seed paired tests
without SciPy. Produces CSVs and figures only; does not write a report.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS = [1337, 42]
CONDITIONS = [
    ("gelu_1k", "GELU 1k · LR 0.001"),
    ("gelu_lr_double", "GELU 1k · LR 0.002"),
    ("swiglu_lr_half", "SwiGLU 1k · LR 0.0005"),
    ("swiglu_1k", "SwiGLU 1k · LR 0.001"),
    ("swiglu_lr_double", "SwiGLU 1k · LR 0.002"),
    ("gelu_2k", "GELU 2k · LR 0.001"),
    ("swiglu_2k", "SwiGLU 2k · LR 0.001"),
]

PAIRS = [
    ("SwiGLU - GELU, 1k, LR 0.001", "swiglu_1k", "gelu_1k"),
    ("SwiGLU - GELU, 1k, LR 0.002", "swiglu_lr_double", "gelu_lr_double"),
    ("SwiGLU - GELU, 2k, LR 0.001", "swiglu_2k", "gelu_2k"),
    ("SwiGLU LR 0.0005 - 0.001", "swiglu_lr_half", "swiglu_1k"),
    ("SwiGLU LR 0.002 - 0.001", "swiglu_lr_double", "swiglu_1k"),
    ("GELU LR 0.002 - 0.001", "gelu_lr_double", "gelu_1k"),
    ("GELU 2k - 1k", "gelu_2k", "gelu_1k"),
    ("SwiGLU 2k - 1k", "swiglu_2k", "swiglu_1k"),
]
RECIPE_ARMS = ["gpt_textbook", "rmsnorm_rope", "wsd_adamw", "wsd_muon"]


def two_seed_ttest(deltas):
    """Return (t, two-sided p, Cohen dz), exact t distribution for df=1."""
    avg = mean(deltas)
    sd = stdev(deltas)
    if sd == 0:
        return (math.inf if avg > 0 else -math.inf if avg < 0 else 0.0), (0.0 if avg != 0 else 1.0), (math.inf if avg != 0 else 0.0)
    t = avg / (sd / math.sqrt(2))
    p = 1 - 2 * math.atan(abs(t)) / math.pi
    return t, max(0.0, min(1.0, p)), avg / sd


def holm_adjust(p_values):
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    results = [0.0] * len(p_values)
    running = 0.0
    m = len(p_values)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p_values[i])
        results[i] = min(1.0, running)
    return results


def write_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def scatter_mean(ax, xs, groups, data, ylabel=None, ylabels=None, colors=None):
    """Show all seed values and mean +/- sample SD at the provided x coordinates."""
    for i, (x, name) in enumerate(zip(xs, groups)):
        values = [data[(name, s)] for s in SEEDS]
        col = colors[i] if colors else f"C{i}"
        ax.errorbar([x], [mean(values)], yerr=[stdev(values)], fmt="D", capsize=4,
                    markersize=6, color=col, zorder=4, lw=1.6)
        for seed, jitter, shape in [(1337, 0.975, "o"), (42, 1.025, "s")]:
            ax.scatter(x * jitter, data[(name, seed)], marker=shape, s=32,
                       facecolor="white", edgecolor=col, linewidth=1.4, zorder=5)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=.22)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="HW2 repository root")
    parser.add_argument("--out", type=Path, help="Output folder (default: task2_training_recipe/swiglu_extra_credit/statistics)")
    args = parser.parse_args()
    root = args.root.resolve()
    out = (args.out or root / "task2_training_recipe/swiglu_extra_credit/statistics").resolve()
    out.mkdir(parents=True, exist_ok=True)

    base_csv = root / "task2_training_recipe/swiglu_extra_credit/swiglu_runs.csv"
    if not base_csv.is_file():
        raise FileNotFoundError(f"Missing source CSV: {base_csv}")
    data = {}
    attributes = {}
    with base_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            key = (row["condition"], int(row["seed"]))
            if key in data:
                raise ValueError(f"Duplicate condition-seed: {key}")
            data[key] = float(row["val_bpb"])
            attributes[key] = row
    for seed in SEEDS:
        source = root / f"task2_training_recipe/sweeps/hw2_gelu_lr_double/gelu_lr0p0020_s{seed}/metrics.json"
        if not source.exists():
            raise FileNotFoundError(f"Missing GELU LR control: {source}")
        met = json.loads(source.read_text())
        if int(met["seed"]) != seed or int(met["steps"]) != 1000 or int(met["tokens_seen"]) != 16384000 or int(met["params"]) != 3410176:
            raise AssertionError(f"GELU control unexpected metadata for seed {seed}: {met}")
        data[("gelu_lr_double", seed)] = float(met["val_bpb"])
        attributes[("gelu_lr_double", seed)] = {
            "params": met["params"], "tokens_seen": met["tokens_seen"],
            "steps": met["steps"], "train_minutes": float(met["train_time_sec"])/60,
        }

    expected = {(name,s) for name,_ in CONDITIONS for s in SEEDS}
    if not expected.issubset(data):
        raise ValueError(f"Missing observations: {sorted(expected - set(data))}")

    summary = []
    for condition, label in CONDITIONS:
        vals = [data[(condition,seed)] for seed in SEEDS]
        m, sd = mean(vals), stdev(vals)
        a = attributes[(condition,SEEDS[0])]
        summary.append({"condition": condition, "label": label, "n_seeds":2,
                        "seed_1337_bpb":vals[0], "seed_42_bpb":vals[1],
                        "mean_bpb":m, "sample_sd_bpb":sd,
                        "steps":a["steps"], "train_tokens":a.get("tokens_seen", ""),
                        "total_parameters":a["params"]})
    write_csv(out/"swiglu_statistical_summary.csv", summary, list(summary[0]))

    comparisons = []
    for title, lhs, rhs in PAIRS:
        d = [data[(lhs,s)] - data[(rhs,s)] for s in SEEDS]
        t, p, dz = two_seed_ttest(d)
        comparisons.append({"comparison":title,"lhs":lhs,"rhs":rhs,
                            "seed_1337_delta_bpb":d[0],"seed_42_delta_bpb":d[1],
                            "mean_delta_bpb":mean(d),"sample_sd_of_deltas":stdev(d),
                            "paired_t_df1":t,"two_sided_p_unadjusted":p,
                            "cohen_dz_exploratory":dz})
    for label, parts in [
        ("Interaction: LR improvement SwiGLU minus GELU", ("swiglu_lr_double","swiglu_1k","gelu_lr_double","gelu_1k")),
        ("Interaction: extra tokens SwiGLU minus GELU", ("swiglu_2k","swiglu_1k","gelu_2k","gelu_1k")),
    ]:
        a,b,c,d = parts
        values=[(data[(a,s)]-data[(b,s)]) - (data[(c,s)]-data[(d,s)]) for s in SEEDS]
        t,p,dz=two_seed_ttest(values)
        comparisons.append({"comparison":label,"lhs":f"{a}-{b}","rhs":f"{c}-{d}",
                            "seed_1337_delta_bpb":values[0],"seed_42_delta_bpb":values[1],
                            "mean_delta_bpb":mean(values),"sample_sd_of_deltas":stdev(values),
                            "paired_t_df1":t,"two_sided_p_unadjusted":p,
                            "cohen_dz_exploratory":dz})
    holm = holm_adjust([x["two_sided_p_unadjusted"] for x in comparisons])
    for row,p in zip(comparisons,holm):
        row["holm_p_all_10_exploratory"] = p
        row["nominal_p_less_0p05"] = row["two_sided_p_unadjusted"] < .05
        row["holm_p_less_0p05"] = p < .05
    write_csv(out/"swiglu_paired_tests.csv", comparisons, list(comparisons[0]))

    # 1k LR sweep: mean +/- SD diamonds and individual seed points.
    fig, ax = plt.subplots(figsize=(8,4.8), dpi=170)
    colors={"gelu":"#246180", "swiglu":"#b05b37"}
    for act in ("gelu", "swiglu"):
        series = [(0.001,"gelu_1k"),(0.002,"gelu_lr_double")] if act=="gelu" else [(0.0005,"swiglu_lr_half"),(0.001,"swiglu_1k"),(0.002,"swiglu_lr_double")]
        c=colors[act]
        xs=[v[0] for v in series]
        ms=[mean([data[(name,s)] for s in SEEDS]) for _,name in series]
        ax.plot(xs,ms,lw=1.7,color=c,label=act.upper() if act=="gelu" else "SwiGLU")
        for x,name in series:
            vals=[data[(name,s)] for s in SEEDS]
            ax.errorbar([x],[mean(vals)],yerr=[stdev(vals)],color=c,fmt='D',capsize=4,lw=1.5,markersize=5,zorder=4)
            for seed,jitter,shape in [(1337,0.978,'o'),(42,1.022,'s')]:
                ax.scatter(x*jitter,data[(name,seed)],marker=shape,s=30,edgecolors=c,facecolors='white',zorder=5,linewidths=1.3)
    ax.set_xscale("log",base=2)
    ax.set_xticks([0.0005,0.001,0.002],['0.0005','0.001','0.002'])
    ax.set_xlabel("Learning rate (log2 scale)")
    ax.set_ylabel("Final validation bpb (lower is better)")
    ax.set_title("GELU vs SwiGLU | Learning-rate sensitivity, 1k steps")
    ax.legend(frameon=False)
    ax.grid(axis="y",alpha=.2)
    ax.text(.99,-.18,"Filled diamonds: mean; whiskers: sample SD; circles/squares: individual seeds",
            transform=ax.transAxes,ha='right',fontsize=8)
    fig.tight_layout()
    fig.savefig(out/"swiglu_lr_seed_points.png", bbox_inches="tight")
    plt.close(fig)
    print('Saved',out/"swiglu_lr_seed_points.png")

    fig, ax = plt.subplots(figsize=(7.6,4.6),dpi=170)
    for act, lo, hi, c in [('GELU','gelu_1k','gelu_2k','#246180'),('SwiGLU','swiglu_1k','swiglu_2k','#b05b37')]:
        xs=[16.384,32.768]
        ms=[mean([data[(x,s)] for s in SEEDS]) for x in (lo,hi)]
        ax.plot(xs,ms,label=act,color=c,lw=1.7)
        for x,name in zip(xs,(lo,hi)):
            vals=[data[(name,s)] for s in SEEDS]
            ax.errorbar([x],[mean(vals)],yerr=[stdev(vals)],fmt='D',capsize=4,color=c,lw=1.5,markersize=5)
            for seed,jitter,shape in [(1337,-.5,'o'),(42,.5,'s')]:
                ax.scatter(x+jitter,data[(name,seed)],marker=shape,s=30,edgecolors=c,facecolors='white',zorder=5,linewidths=1.3)
    ax.set_xticks([16.384,32.768],['16.384M (1k steps)','32.768M (2k steps)'])
    ax.set_xlabel("Training tokens / steps")
    ax.set_ylabel("Final validation bpb (lower is better)")
    ax.set_title("GELU vs SwiGLU | Token-budget sensitivity")
    ax.legend(frameon=False)
    ax.grid(axis='y',alpha=.2)
    ax.text(.99,-.18,"Filled diamonds: mean; whiskers: sample SD; circles/squares: individual seeds",
            transform=ax.transAxes,ha='right',fontsize=8)
    fig.tight_layout()
    fig.savefig(out/"swiglu_budget_seed_points.png", bbox_inches="tight")
    plt.close(fig)
    print('Saved',out/"swiglu_budget_seed_points.png")

    # Mandatory recipe statistical check (three adjacent comparisons, two seeds).
    recipe_data = {}
    for arm in RECIPE_ARMS:
        for seed in SEEDS:
            path=root/f"task2_training_recipe/sweeps/hw2_recipe/{arm}_s{seed}/metrics.json"
            if not path.exists():
                raise FileNotFoundError(f"Missing recipe metrics: {path}")
            recipe_data[(arm,seed)]=float(json.loads(path.read_text())["val_bpb"])
    recipe_tests=[]
    for before,after in zip(RECIPE_ARMS,RECIPE_ARMS[1:]):
        d=[recipe_data[(after,s)]-recipe_data[(before,s)] for s in SEEDS]
        t,p,dz=two_seed_ttest(d)
        recipe_tests.append({"change":f"{before} -> {after}","seed_1337_delta":d[0],"seed_42_delta":d[1],
                             "mean_delta_bpb":mean(d),"sample_sd_of_deltas":stdev(d),
                             "two_sided_p_unadjusted":p,"cohen_dz_exploratory":dz})
    for row,p in zip(recipe_tests,holm_adjust([x['two_sided_p_unadjusted'] for x in recipe_tests])):
        row['holm_p_within_three']=p
    write_csv(out/"recipe_paired_tests.csv",recipe_tests,list(recipe_tests[0]))

    fig,ax=plt.subplots(figsize=(8,4.6),dpi=170)
    for idx,arm in enumerate(RECIPE_ARMS):
        vals=[recipe_data[(arm,s)] for s in SEEDS]
        ax.errorbar([idx],[mean(vals)],yerr=[stdev(vals)],fmt='D',capsize=4,color='#246180',markersize=6)
        ax.scatter([idx-.06,idx+.06],vals,s=33,marker='o',facecolors='white',edgecolors='#246180',linewidths=1.4,zorder=5)
    ax.set_xticks(range(4),['Textbook GPT','RMSNorm + RoPE','WSD + AdamW','WSD + Muon'])
    ax.set_ylabel('Final validation bpb (lower is better)')
    ax.set_title('Mandatory recipe study | Both seeds and mean ± SD')
    ax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    fig.savefig(out/"recipe_summary_seed_points.png",bbox_inches='tight')
    plt.close(fig)
    print('Saved',out/"recipe_summary_seed_points.png")

    print("\nSummary (all values are descriptive; n=2 per configuration):")
    for row in summary:
        print(f"  {row['condition']:20s} {row['mean_bpb']:.4f} ± {row['sample_sd_bpb']:.4f}")
    print("\nSignificance: exact paired t(df=1), two-sided, no more than 2 seeds.")
    print('The tests are exploratory; please do not infer reliable population-level effects.')
    print('No original experiment outputs or reports were altered.')


if __name__ == "__main__":
    main()
