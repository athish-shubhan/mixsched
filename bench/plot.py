#!/usr/bin/env python3
"""Figures and results/SUMMARY.md for MixSched."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(src) if l.strip()]
for r in rows:
    r["trace_name"] = "Seren" if "seren" in r["trace"] else "Kalos"
    r["nodes"] = (r["gpus"] - 384) // 8  # general-pool nodes (the inference pool is 48 nodes)
    r["window"] = f"{r['trace_name']}, days {int(r['from_day'])}-{int(r['from_day'] + 14)}"

POL = ["fifo", "binpack", "kueue", "kueue-binpack", "mixsched"]
NAME = {"kueue": "lending + spread", "kueue-binpack": "lending + binpack"}
COL = {"fifo": "#9aa5b1", "binpack": "#5b8def", "kueue": "#e8a33d", "kueue-binpack": "#c75b7a", "mixsched": "#2bb3a3"}
WHAT = {"mixsched": "(none)", "mixsched-nofrag": "fragmentation-aware placement (spread instead)",
        "mixsched+resv": "(adds EASY reservation for blocked training gangs)", "mixsched-noshare": "eval GPU sharing (MPS)",
        "mixsched-nobatch": "adaptive eval batching (one model load per batch)", "mixsched-lendall": "lend only to evals (lends to all work)",
        "mixsched-newest": "checkpoint-aware victims (newest first)", "mixsched-nopredict": "predictive reclaim",
        "mixsched-nolease": "lease-aware lending", "mixsched-noevalfirst": "eval-first ordering"}



# Every lending or MixSched number was measured before four simulator fixes.
def dag(policy):
    return " †" if policy.startswith(("mixsched", "kueue")) else ""


md = ["# MixSched results", "",
      "Trace replay of the public Acme job logs (Hu et al., NSDI '24) on a simulated cluster: real job sizes, types, "
      "submit times and runtimes; simulated placement, queueing, sharing and preemption. The inference fleet is synthetic "
      "(Acme has none): a diurnal demand of 115-384 GPUs on its own 48-node pool. Effective utilization counts GPUs doing "
      "work: training/eval/debug plus inference replicas that serve actual demand (warm idle replicas excluded). "
      "See docs/DESIGN.md for the model.", "",
      "† depends on MixSched or lending runs made before four simulator bugs were fixed in code on 25 Dec; numbers not re-measured. "
      "It marks every number in the row, and each marked statement. See README \"Limits\".", ""]


def fmt_s(x):
    if x >= 3600:
        return f"{x/3600:.1f} h"
    if x >= 60:
        return f"{x/60:.1f} min"
    return f"{x:.0f} s"


windows = []
for r in rows:
    if r["window"] not in windows:
        windows.append(r["window"])

rec = {r["window"]: r for r in rows if r["policy"] == "recorded"}
if rec:
    md += ["## Is the simulated queueing realistic?", "",
           "The trace says how long each job really waited. The real cluster had 286 nodes, other users, failures, quotas and a scheduler nobody has described in detail; "
           "the simulator has none of that. The first line of each window is the trace, the others are the simulator at the same size.", "",
           "| window | source | eval queue p50 / p99 | training queue p50 / p99 | training slowdown (mean) |", "|---|---|---|---|---|"]
    for w, r0 in rec.items():
        for r in [r0] + [r for r in rows if r["window"] == w and r["nodes"] == 286 and r["policy"] in ("fifo", "binpack", "mixsched")]:
            md.append(f"| {w} | {'**recorded**' if r is r0 else 'simulated ' + r['policy'] + dag(r['policy'])} | {fmt_s(r['eval_queue_p50_s'])} / {fmt_s(r['eval_queue_p99_s'])} | "
                      f"{fmt_s(r['train_queue_p50_s'])} / {fmt_s(r['train_queue_p99_s'])} | {r['train_jct_slowdown_mean']:.2f} |")
    md.append("")

for w in windows:
    rs = [r for r in rows if r["window"] == w and r["policy"] in POL]
    if not rs:
        continue
    md += [f"## {w}: {rs[0]['jobs']:,} GPU jobs", "",
           "| general nodes | policy | GPU allocation | effective utilization | fragmentation | eval queue p50 / p99 | training queue p50 / p99 | training JCT slowdown (mean) | inference SLO | GPU-h lost to preemption |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for n in sorted({r["nodes"] for r in rs}, reverse=True):
        for p in POL:
            for r in rs:
                if r["nodes"] == n and r["policy"] == p:
                    md.append(f"| {n} | {NAME.get(p, p)}{dag(p)} | {100*r['gpu_allocation_ratio']:.1f}% | {100*r['effective_utilization']:.1f}% | {r['node_fragmentation_ratio']:.3f} | "
                              f"{fmt_s(r['eval_queue_p50_s'])} / {fmt_s(r['eval_queue_p99_s'])} | {fmt_s(r['train_queue_p50_s'])} / {fmt_s(r['train_queue_p99_s'])} | "
                              f"{r['train_jct_slowdown_mean']:.2f} | {100*r['inference_slo_attainment']:.2f}% | {r['gpu_hours_lost_to_preemption']:.0f} |")
    md.append("")
    if rs[0]["trace_name"] == "Seren":
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for p in POL:
            pts = sorted([r for r in rs if r["policy"] == p], key=lambda r: r["effective_utilization"])
            if not pts:
                continue
            x = [100 * r["effective_utilization"] for r in pts]
            axes[0].plot(x, [max(r["eval_queue_p99_s"], 1) / 60 for r in pts], "-o", c=COL[p], label=NAME.get(p, p))
            axes[1].plot(x, [max(r["train_jct_slowdown_mean"], 1) for r in pts], "-o", c=COL[p])
        axes[0].set_title(f"{w}: eval queueing p99")
        axes[0].set_ylabel("minutes (log)")
        axes[1].set_title(f"{w}: training JCT slowdown (mean)")
        axes[1].set_ylabel("slowdown (log)")
        for ax in axes:
            ax.set_yscale("log")
            ax.set_xlabel("effective GPU utilization (%), 3 cluster sizes")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"seren_days{int(rs[0]['from_day'])}.png"), dpi=140)

    ab = [r for r in rows if r["window"] == w and r["nodes"] == 200 and r["policy"].startswith("mixsched")]
    if len(ab) > 1:
        md += [f"### Ablations, {w}, 200 general nodes: one MixSched mechanism changed at a time", "",
               "| variant | mechanism changed | eval queue p99 | training queue p99 | training JCT slowdown | fragmentation | inference SLO | preemptions | GPU-h lost |",
               "|---|---|---|---|---|---|---|---|---|"]
        for p in WHAT:
            for r in ab:
                if r["policy"] == p:
                    md.append(f"| {p}{dag(p)} | {WHAT[p]} | {fmt_s(r['eval_queue_p99_s'])} | {fmt_s(r['train_queue_p99_s'])} | "
                              f"{r['train_jct_slowdown_mean']:.2f} | {r['node_fragmentation_ratio']:.3f} | {100*r['inference_slo_attainment']:.2f}% | {r['preemptions']} | {r['gpu_hours_lost_to_preemption']:.0f} |")
        md.append("")

# ---------------------------------------------------------------- the same replays with shifted submit times
jp = os.path.join(out, "jitter.jsonl")
if os.path.exists(jp):
    import statistics as st
    js = [json.loads(l) for l in open(jp) if l.strip()]
    J = {(int(r["from_day"]), r["policy"], r["seed"]): r for r in js}
    fd, sd = sorted({k[0] for k in J}, reverse=True), sorted({k[2] for k in J})
    order = [q for q in ["binpack", "kueue-binpack", "mixsched", *WHAT] if any(k[1] == q for k in J)]
    order = list(dict.fromkeys(order))
    COLS = [("eval_queue_p99_s", "eval queue p99, h", 3600, 1), ("train_queue_p99_s", "training queue p99, h", 3600, 1),
            ("train_jct_slowdown_mean", "training slowdown", 1, 1), ("gpu_hours_lost_to_preemption", "GPU-h lost", 1, 0),
            ("inference_slo_attainment", "inference SLO, %", .01, 2)]
    md += ["## How much of this is chance? Replays with shifted submit times", "",
           f"Near its limit the cluster reacts strongly to small changes. Here every submit time moves by a random 0 to {js[0]['jitter_s']:.0f} s, {len(sd)} times, with the same shifts for every policy. "
           "200 general nodes. Cells: median (lowest to highest).", ""]
    val = lambda d, q, k, u: [J[d, q, s][k] / u for s in sd]
    for d in fd:
        md += [f"Seren, days {d}-{d + 14}:", "", "| policy | " + " | ".join(c[1] for c in COLS) + " |", "|---|" + "---|" * len(COLS)]
        for q in order:
            md.append(f"| {NAME.get(q, q)}{dag(q)} | " + " | ".join(f"{st.median(v):.{n}f} ({min(v):.{n}f} to {max(v):.{n}f})" for k, _, u, n in COLS for v in [val(d, q, k, u)]) + " |")
        md.append("")
    wins = lambda a, b, k: [sum(J[d, a, s][k] < J[d, b, s][k] for s in sd) for d in fd]
    md += [f"Marks fixed before the first run. Each needs at least 9 of {len(sd)} seeds on both windows (days {fd[0]} / days {fd[1]}):", ""]
    for what, a, b, k in (("MixSched has a lower eval queue p99 than bin packing", "mixsched", "binpack", "eval_queue_p99_s"),
                          ("MixSched has a lower training slowdown than bin packing", "mixsched", "binpack", "train_jct_slowdown_mean"),
                          ("MixSched has a lower training slowdown than lending + binpack", "mixsched", "kueue-binpack", "train_jct_slowdown_mean"),
                          ("fragmentation-aware placement lowers the training slowdown", "mixsched", "mixsched-nofrag", "train_jct_slowdown_mean"),
                          ("leases lower the GPU-hours lost", "mixsched", "mixsched-nolease", "gpu_hours_lost_to_preemption")):
        w = wins(a, b, k)
        md.append(f"- {'PASS' if min(w) >= 9 else 'FAIL'}: {what}. {w[0]} / {w[1]} of {len(sd)}. \u2020")
    md.append("")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    show = [q for q in ("binpack", "kueue-binpack", "mixsched") if q in order]
    for ax, (k, lab, u, _) in zip(axes, (COLS[0], COLS[2])):
        for i, d in enumerate(fd):
            for j, q in enumerate(show):
                y = i * 4 + j
                v = val(d, q, k, u)
                ax.plot([min(v), max(v)], [y, y], color=COL[q], lw=2, alpha=.5)
                ax.plot(v, [y] * len(v), "o", color=COL[q], ms=5, mec="white", mew=.7, label=NAME.get(q, q) if i == 0 else None)
        ax.set_xlabel(lab + " (one dot per replay)")
        ax.set_xlim(left=0)
        ax.grid(axis="x", alpha=.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks([1, 5], [f"days {d}-{d + 14}" for d in fd])
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(os.path.join(out, "jitter.png"), dpi=140)

# ---------------------------------------------------------------- Alibaba GPU trace v2023: FGD workload inflation
fg = os.path.join(out, "fgd.jsonl")
if os.path.exists(fg):
    import statistics as st
    rs = [json.loads(l) for l in open(fg) if l.strip()]
    pols = ["random", "dotprod", "clustering", "packing", "bestfit", "mixsched", "fgd"]
    label = {"random": "Random", "dotprod": "Dot-product", "clustering": "GPU clustering", "packing": "GPU packing", "bestfit": "Best-fit",
             "mixsched": "MixSched whole-GPU frag score", "fgd": "FGD"}
    curves = {}
    for p in pols:
        prs = [r for r in rs if r["policy"] == p]
        if not prs:
            continue
        xs = [pt["arrived_pct"] for pt in prs[0]["points"]]
        ys = [st.mean([r["points"][i]["unallocated_pct"] for r in prs if i < len(r["points"])]) for i in range(len(xs))]
        curves[p] = (xs, ys, len(prs))
    if curves:
        fig, ax = plt.subplots(figsize=(7, 4))
        for p, (xs, ys, n) in curves.items():
            ax.plot(xs, ys, label=label[p], lw=2 if p in ("fgd", "mixsched") else 1)
        ax.set_xlabel("arrived GPU demand (% of cluster capacity)")
        ax.set_ylabel("GPU capacity unallocated (%)")
        ax.set_xlim(60, 130)
        ax.set_ylim(0, 45)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_title("Alibaba GPU trace v2023: workload inflation (1,213 nodes, 6,212 GPUs)")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fgd_inflation.png"), dpi=140)

        def at(p, x):
            xs, ys, _ = curves[p]
            return min(zip(xs, ys), key=lambda t: abs(t[0] - x))[1]
        n = list(curves.values())[0][2]
        md += ["## Fragmentation on the Alibaba GPU trace v2023 (FGD's workload-inflation experiment)", "",
               f"Tasks sampled with replacement from `openb_pod_list_default` (8,152 tasks: shared-GPU, whole-GPU and CPU-only) and placed one at a time on the "
               f"1,213 GPU nodes of `openb_node_list_gpu_node` with no departures; a task that does not fit is dropped. Mean of {n} sampling seeds. "
               "Unallocated GPU capacity at a given arrived demand is what fragmentation (and CPU, memory and GPU-model constraints) wasted.", "",
               "| policy | unallocated at 80% arrived | at 90% | at 100% | at 120% |", "|---|---|---|---|---|"]
        for p in curves:
            md.append(f"| {label[p]} | {at(p,80):.1f}% | {at(p,90):.1f}% | {at(p,100):.1f}% | {at(p,120):.1f}% |")
        if "fgd" in curves:
            best = min((at(p, 100), p) for p in curves if p != "fgd")
            by = {p: {r["seed"]: next(pt["unallocated_pct"] for pt in r["points"] if round(pt["arrived_pct"]) == 100) for r in rs if r["policy"] == p} for p in curves}
            md += ["", "Range over seeds at 100% arrived: " + "; ".join(f"{label[p]} {min(v.values()):.1f} to {max(v.values()):.1f}" for p, v in by.items())
                   + f". All policies get the same task sequence per seed; FGD is lowest in {sum(all(by['fgd'][s] < by[p][s] for p in by if p != 'fgd') for s in by['fgd'])} of {len(by['fgd'])} seeds."]
            md += ["", f"At 100% arrived, FGD leaves {at('fgd',100):.1f}% unallocated against {best[0]:.1f}% for the best baseline ({label[best[1]]}): "
                   f"{100*(1-at('fgd',100)/best[0]):.0f}% less capacity wasted.", ""]

# ---------------------------------------------------------------- KWOK: real kube-scheduler
kw = os.path.join(out, "k8s.jsonl")
if os.path.exists(kw):
    import statistics as st
    rs = [json.loads(l) for l in open(kw) if l.strip()]
    md += ["## Real control plane: kube-scheduler with the MixSched plugin on KWOK fake GPU nodes", "",
           "kube-apiserver and kube-scheduler v1.34.2, etcd 3.6.4 and KWOK 0.7.0, all built from source; no controller-manager (the benchmark creates the namespace's service account and removes the not-ready taint that the node lifecycle controller would). Nodes advertise 8 `nvidia.com/gpu` each. "
           "Each run fills the cluster to 90% of its GPUs with one job mix (55% single-GPU evals, small training jobs, 1-8-node training gangs of 8-GPU pods). "
           "Everything, including the benchmark client, shares one 2-vCPU VM. Attempt latency is kube-scheduler's `scheduling_attempt_duration_seconds` "
           "for successful attempts: from the start of the attempt through filtering, scoring, Permit (including a gang member's wait for the rest of its gang) "
           "and the bind call. Score p99 is the scoring extension point alone, all score plugins of the profile. pods/s counts bound pods over the time to the last bind. "
           "Mean over the workload seeds shown.", "",
           "| nodes | scheduler | seeds | pods/s | attempt p50 ms | attempt p99 ms | Score p99 ms | GPU allocation | fragmentation | whole 8-GPU jobs that still fit | unscheduled pods |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in sorted({r["nodes"] for r in rs}):
        for cfg in ["default", "binpack", "mixsched"]:
            g = [r for r in rs if r["nodes"] == n and r["scheduler"] == cfg]
            if not g:
                continue
            m = lambda f: st.mean([f(r) for r in g])
            md.append(f"| {n:,} | {cfg} | {len(g)} | {m(lambda r: r['pods_per_sec']):.0f} | {m(lambda r: (r.get('scheduling_attempt_ms') or {}).get('p50', 0)):.1f} | "
                      f"{m(lambda r: (r.get('scheduling_attempt_ms') or {}).get('p99', 0)):.1f} | {m(lambda r: (r.get('score_extension_ms') or {}).get('p99', 0)):.2f} | "
                      f"{100*m(lambda r: r['gpu_allocation_ratio']):.1f}% | {m(lambda r: r['node_fragmentation_ratio']):.3f} | {m(lambda r: r['whole_node_jobs_fit_after']):.0f} | "
                      f"{m(lambda r: r['unschedulable_pods']):.0f} |")
    md.append("")
    fills = []
    for n in sorted({r["nodes"] for r in rs}):
        f = os.path.join(out, f"fill-{n}.jsonl")
        if os.path.exists(f):
            fills += [json.loads(l) for l in open(f) if l.strip()]
    if fills:
        md += ["### Fidelity: the simulator's placement vs the real scheduler on the same job sequence", "",
               "| nodes | policy | simulator fragmentation | KWOK fragmentation | simulator whole-node fits | KWOK whole-node fits |", "|---|---|---|---|---|---|"]
        pair = {"spread": "default", "binpack": "binpack", "frag": "mixsched"}
        for n in sorted({r["nodes"] for r in fills}):
            for sp, kc in pair.items():
                a = [r for r in fills if r["nodes"] == n and r["policy"] == sp]
                b = [r for r in rs if r["nodes"] == n and r["scheduler"] == kc]
                if a and b:
                    md.append(f"| {n:,} | {kc} / {sp} | {st.mean([r['node_fragmentation_ratio'] for r in a]):.3f} | {st.mean([r['node_fragmentation_ratio'] for r in b]):.3f} | "
                              f"{st.mean([r['whole_node_jobs_fit_after'] for r in a]):.0f} | {st.mean([r['whole_node_jobs_fit_after'] for r in b]):.0f} |")
        md.append("")

open(os.path.join(out, "SUMMARY.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
