# MixSched results

Trace replay of the public Acme job logs (Hu et al., NSDI '24) on a simulated cluster: real job sizes, types, submit times and runtimes; simulated placement, queueing, sharing and preemption. The inference fleet is synthetic (Acme has none): a diurnal demand of 115-384 GPUs on its own 48-node pool. Effective utilization counts GPUs doing work: training/eval/debug plus inference replicas that serve actual demand (warm idle replicas excluded). See docs/DESIGN.md for the model.

† depends on MixSched or lending runs made before four simulator bugs were fixed in code on 25 Dec; numbers not re-measured. It marks every number in the row, and each marked statement. See README "Limits".

## Is the simulated queueing realistic?

The trace says how long each job really waited. The real cluster had 286 nodes, other users, failures, quotas and a scheduler nobody has described in detail; the simulator has none of that. The first line of each window is the trace, the others are the simulator at the same size.

| window | source | eval queue p50 / p99 | training queue p50 / p99 | training slowdown (mean) |
|---|---|---|---|---|
| Seren, days 112-126 | **recorded** | 3 s / 1.2 h | 1 s / 38.0 min | 3.40 |
| Seren, days 112-126 | simulated fifo | 0 s / 0 s | 0 s / 0 s | 1.00 |
| Seren, days 112-126 | simulated binpack | 0 s / 0 s | 0 s / 0 s | 1.00 |
| Seren, days 112-126 | simulated mixsched † | 0 s / 0 s | 0 s / 0 s | 1.00 |
| Seren, days 84-98 | **recorded** | 2 s / 1.2 h | 1 s / 13.9 min | 5.44 |
| Seren, days 84-98 | simulated fifo | 0 s / 0 s | 0 s / 0 s | 1.00 |
| Seren, days 84-98 | simulated mixsched † | 0 s / 0 s | 0 s / 0 s | 1.00 |
| Seren, days 84-98 | simulated binpack | 0 s / 0 s | 0 s / 0 s | 1.00 |

## Seren, days 112-126: 164,525 GPU jobs

| general nodes | policy | GPU allocation | effective utilization | fragmentation | eval queue p50 / p99 | training queue p50 / p99 | training JCT slowdown (mean) | inference SLO | GPU-h lost to preemption |
|---|---|---|---|---|---|---|---|---|---|
| 286 | fifo | 68.4% | 63.4% | 0.067 | 0 s / 0 s | 0 s / 0 s | 1.00 | 100.00% | 0 |
| 286 | binpack | 68.4% | 63.4% | 0.054 | 0 s / 0 s | 0 s / 0 s | 1.00 | 100.00% | 0 |
| 286 | lending + spread † | 63.4% | 63.3% | 0.560 | 0 s / 3.1 min | 0 s / 13.3 min | 3.23 | 99.65% | 0 |
| 286 | lending + binpack † | 63.4% | 63.4% | 0.053 | 0 s / 0 s | 0 s / 0 s | 1.00 | 99.65% | 176 |
| 286 | mixsched † | 63.0% | 62.9% | 0.050 | 0 s / 0 s | 0 s / 0 s | 1.00 | 100.00% | 0 |
| 240 | fifo | 79.4% | 73.5% | 0.170 | 0 s / 15.1 min | 0 s / 1.6 min | 1.24 | 100.00% | 0 |
| 240 | binpack | 79.4% | 73.5% | 0.135 | 0 s / 0 s | 0 s / 2 s | 1.07 | 100.00% | 0 |
| 240 | lending + spread † | 72.7% | 72.7% | 0.677 | 0 s / 17.3 min | 0 s / 40.7 min | 6.04 | 99.65% | 47 |
| 240 | lending + binpack † | 73.6% | 73.5% | 0.097 | 0 s / 0 s | 0 s / 0 s | 1.01 | 99.65% | 289 |
| 240 | mixsched † | 73.0% | 73.0% | 0.097 | 0 s / 0 s | 0 s / 0 s | 1.02 | 100.00% | 0 |
| 200 | fifo | 88.1% | 81.3% | 0.523 | 5.6 h / 15.6 h | 7.4 min / 15.8 h | 425.02 | 100.00% | 0 |
| 200 | binpack | 89.3% | 82.5% | 0.388 | 18 s / 2.9 h | 0 s / 3.0 h | 32.39 | 100.00% | 0 |
| 200 | lending + spread † | 80.9% | 80.9% | 0.755 | 0 s / 2.6 h | 0 s / 2.7 h | 47.59 | 99.65% | 302 |
| 200 | lending + binpack † | 84.2% | 84.2% | 0.277 | 0 s / 1.7 h | 0 s / 1.2 h | 9.24 | 99.65% | 2090 |
| 200 | mixsched † | 82.4% | 82.3% | 0.227 | 0 s / 1.8 h | 0 s / 6.0 h | 24.79 | 100.00% | 1 |

### Ablations, Seren, days 112-126, 200 general nodes: one MixSched mechanism changed at a time

| variant | mechanism changed | eval queue p99 | training queue p99 | training JCT slowdown | fragmentation | inference SLO | preemptions | GPU-h lost |
|---|---|---|---|---|---|---|---|---|
| mixsched † | (none) | 1.8 h | 6.0 h | 24.79 | 0.227 | 100.00% | 14 | 1 |
| mixsched-nofrag † | fragmentation-aware placement (spread instead) | 52.7 min | 4.5 h | 29.35 | 0.769 | 100.00% | 2 | 0 |
| mixsched+resv † | (adds EASY reservation for blocked training gangs) | 1.7 h | 3.0 h | 19.03 | 0.222 | 100.00% | 15 | 1 |
| mixsched-noshare † | eval GPU sharing (MPS) | 1.6 h | 1.5 h | 13.52 | 0.230 | 100.00% | 11 | 2 |
| mixsched-nobatch † | adaptive eval batching (one model load per batch) | 1.7 h | 6.0 h | 28.04 | 0.239 | 100.00% | 28 | 1 |
| mixsched-lendall † | lend only to evals (lends to all work) | 1.7 h | 1.6 h | 19.36 | 0.242 | 100.00% | 18 | 1 |
| mixsched-newest † | checkpoint-aware victims (newest first) | 1.8 h | 5.7 h | 27.28 | 0.234 | 100.00% | 19 | 1 |
| mixsched-nopredict † | predictive reclaim | 1.8 h | 5.9 h | 26.26 | 0.225 | 99.65% | 0 | 0 |
| mixsched-nolease † | lease-aware lending | 1.9 h | 5.0 h | 31.00 | 0.249 | 100.00% | 133 | 1709 |
| mixsched-noevalfirst † | eval-first ordering | 2.1 h | 4.1 h | 23.48 | 0.237 | 100.00% | 13 | 1 |

## Seren, days 84-98: 50,963 GPU jobs

| general nodes | policy | GPU allocation | effective utilization | fragmentation | eval queue p50 / p99 | training queue p50 / p99 | training JCT slowdown (mean) | inference SLO | GPU-h lost to preemption |
|---|---|---|---|---|---|---|---|---|---|
| 286 | fifo | 58.3% | 53.3% | 0.017 | 0 s / 0 s | 0 s / 0 s | 1.00 | 100.00% | 0 |
| 286 | binpack | 58.3% | 53.3% | 0.014 | 0 s / 0 s | 0 s / 0 s | 1.00 | 100.00% | 0 |
| 286 | lending + spread † | 53.3% | 53.3% | 0.172 | 0 s / 0 s | 0 s / 0 s | 1.00 | 99.63% | 0 |
| 286 | lending + binpack † | 53.3% | 53.3% | 0.015 | 0 s / 0 s | 0 s / 0 s | 1.00 | 99.63% | 59 |
| 286 | mixsched † | 53.4% | 53.3% | 0.015 | 0 s / 0 s | 0 s / 0 s | 1.00 | 100.00% | 0 |
| 240 | fifo | 67.7% | 61.8% | 0.034 | 0 s / 21 s | 0 s / 0 s | 1.05 | 100.00% | 0 |
| 240 | binpack | 67.7% | 61.8% | 0.029 | 0 s / 0 s | 0 s / 0 s | 1.05 | 100.00% | 0 |
| 240 | lending + spread † | 61.8% | 61.8% | 0.269 | 0 s / 2.4 min | 0 s / 1.6 min | 1.11 | 99.63% | 0 |
| 240 | lending + binpack † | 61.8% | 61.8% | 0.025 | 0 s / 0 s | 0 s / 0 s | 1.03 | 99.63% | 59 |
| 240 | mixsched † | 61.9% | 61.8% | 0.026 | 0 s / 0 s | 0 s / 0 s | 1.07 | 100.00% | 0 |
| 200 | fifo | 78.6% | 71.8% | 0.248 | 0 s / 6.3 h | 0 s / 1.8 h | 23.17 | 100.00% | 0 |
| 200 | binpack | 78.6% | 71.8% | 0.233 | 0 s / 2.6 h | 0 s / 47.6 min | 9.71 | 100.00% | 0 |
| 200 | lending + spread † | 71.8% | 71.8% | 0.487 | 0 s / 6.0 h | 0 s / 48.7 min | 12.43 | 99.63% | 0 |
| 200 | lending + binpack † | 72.0% | 71.9% | 0.131 | 0 s / 1.1 h | 0 s / 17.8 min | 2.87 | 99.63% | 935 |
| 200 | mixsched † | 71.9% | 71.8% | 0.103 | 0 s / 1.3 h | 0 s / 33.3 min | 6.18 | 100.00% | 2 |

### Ablations, Seren, days 84-98, 200 general nodes: one MixSched mechanism changed at a time

| variant | mechanism changed | eval queue p99 | training queue p99 | training JCT slowdown | fragmentation | inference SLO | preemptions | GPU-h lost |
|---|---|---|---|---|---|---|---|---|
| mixsched † | (none) | 1.3 h | 33.3 min | 6.18 | 0.103 | 100.00% | 2 | 2 |
| mixsched-nofrag † | fragmentation-aware placement (spread instead) | 3.0 h | 1.4 h | 15.32 | 0.485 | 100.00% | 0 | 0 |
| mixsched+resv † | (adds EASY reservation for blocked training gangs) | 1.4 h | 38.8 min | 6.58 | 0.092 | 100.00% | 0 | 0 |
| mixsched-noshare † | eval GPU sharing (MPS) | 1.3 h | 33.6 min | 6.56 | 0.106 | 100.00% | 2 | 2 |
| mixsched-nobatch † | adaptive eval batching (one model load per batch) | 1.3 h | 33.3 min | 6.18 | 0.103 | 100.00% | 2 | 2 |
| mixsched-lendall † | lend only to evals (lends to all work) | 1.2 h | 26.9 min | 3.50 | 0.116 | 100.00% | 6 | 4 |
| mixsched-newest † | checkpoint-aware victims (newest first) | 1.3 h | 33.3 min | 6.18 | 0.103 | 100.00% | 2 | 2 |
| mixsched-nopredict † | predictive reclaim | 1.3 h | 33.2 min | 6.18 | 0.102 | 99.63% | 0 | 0 |
| mixsched-nolease † | lease-aware lending | 1.2 h | 31.1 min | 6.18 | 0.105 | 100.00% | 15 | 1191 |
| mixsched-noevalfirst † | eval-first ordering | 1.1 h | 27.1 min | 5.46 | 0.110 | 100.00% | 1 | 0 |

## Kalos, days 46-60: 7,081 GPU jobs

| general nodes | policy | GPU allocation | effective utilization | fragmentation | eval queue p50 / p99 | training queue p50 / p99 | training JCT slowdown (mean) | inference SLO | GPU-h lost to preemption |
|---|---|---|---|---|---|---|---|---|---|
| 302 | fifo | 45.4% | 40.6% | 0.001 | 0 s / 0 s | 0 s / 0 s | 1.00 | 99.99% | 0 |
| 302 | binpack | 45.4% | 40.6% | 0.001 | 0 s / 0 s | 0 s / 0 s | 1.00 | 99.99% | 0 |
| 302 | lending + spread † | 40.6% | 40.6% | 0.086 | 0 s / 0 s | 0 s / 0 s | 1.00 | 99.61% | 0 |
| 302 | lending + binpack † | 40.6% | 40.6% | 0.003 | 0 s / 0 s | 0 s / 0 s | 1.00 | 99.61% | 0 |
| 302 | mixsched † | 40.6% | 40.6% | 0.003 | 0 s / 0 s | 0 s / 0 s | 1.00 | 99.99% | 0 |
| 150 | fifo | 80.2% | 71.8% | 0.005 | 0 s / 0 s | 0 s / 18 s | 1.00 | 99.99% | 0 |
| 150 | binpack | 80.2% | 71.8% | 0.005 | 0 s / 0 s | 0 s / 18 s | 1.00 | 99.99% | 0 |
| 150 | lending + spread † | 71.8% | 71.7% | 0.352 | 0 s / 0 s | 0 s / 18 s | 1.00 | 99.61% | 0 |
| 150 | lending + binpack † | 71.8% | 71.7% | 0.015 | 0 s / 0 s | 0 s / 18 s | 1.00 | 99.61% | 0 |
| 150 | mixsched † | 71.8% | 71.7% | 0.016 | 0 s / 0 s | 0 s / 18 s | 1.00 | 99.99% | 0 |

## How much of this is chance? Replays with shifted submit times

Near its limit the cluster reacts strongly to small changes. Here every submit time moves by a random 0 to 60 s, 10 times, with the same shifts for every policy. 200 general nodes. Cells: median (lowest to highest).

Seren, days 112-126:

| policy | eval queue p99, h | training queue p99, h | training slowdown | GPU-h lost | inference SLO, % |
|---|---|---|---|---|---|
| binpack | 6.2 (2.8 to 9.6) | 5.9 (3.2 to 8.3) | 46.4 (30.8 to 61.5) | 0 (0 to 0) | 99.99 (99.99 to 100.00) |
| lending + binpack † | 2.0 (0.4 to 2.3) | 1.6 (0.7 to 2.1) | 12.9 (5.0 to 19.6) | 2081 (1272 to 2666) | 99.65 (99.64 to 99.65) |
| mixsched † | 1.8 (1.7 to 1.9) | 6.1 (2.4 to 6.4) | 28.6 (22.5 to 31.3) | 1 (0 to 2) | 99.99 (99.99 to 100.00) |
| mixsched-nofrag † | 1.1 (0.5 to 1.4) | 4.2 (1.7 to 4.9) | 32.1 (24.0 to 35.7) | 0 (0 to 0) | 99.99 (99.99 to 100.00) |
| mixsched-noshare † | 1.7 (1.6 to 1.7) | 4.3 (4.3 to 4.3) | 49.4 (48.1 to 50.6) | 1 (0 to 3) | 99.99 (99.99 to 100.00) |
| mixsched-nobatch † | 1.7 (1.6 to 1.9) | 4.1 (1.7 to 6.4) | 25.4 (20.0 to 32.0) | 1 (0 to 2) | 99.99 (99.99 to 100.00) |
| mixsched-lendall † | 1.8 (1.6 to 1.9) | 1.8 (1.4 to 2.5) | 21.0 (18.8 to 26.1) | 2 (1 to 3) | 99.99 (99.99 to 100.00) |
| mixsched-nolease † | 1.8 (1.6 to 1.9) | 4.9 (2.0 to 6.2) | 27.8 (22.0 to 30.2) | 2086 (947 to 2396) | 99.99 (99.99 to 100.00) |
| mixsched-noevalfirst † | 2.2 (1.7 to 2.3) | 4.0 (1.7 to 4.3) | 23.3 (19.5 to 25.6) | 1 (0 to 2) | 99.99 (99.99 to 100.00) |

Seren, days 84-98:

| policy | eval queue p99, h | training queue p99, h | training slowdown | GPU-h lost | inference SLO, % |
|---|---|---|---|---|---|
| binpack | 3.3 (2.4 to 3.9) | 0.7 (0.6 to 0.8) | 8.8 (8.4 to 9.8) | 0 (0 to 0) | 100.00 (99.99 to 100.00) |
| lending + binpack † | 0.9 (0.3 to 1.2) | 0.3 (0.3 to 0.3) | 2.7 (2.5 to 2.8) | 971 (805 to 1187) | 99.64 (99.63 to 99.64) |
| mixsched † | 1.3 (1.0 to 1.7) | 0.5 (0.5 to 0.6) | 6.2 (5.7 to 6.5) | 0 (0 to 1) | 100.00 (99.99 to 100.00) |
| mixsched-nofrag † | 2.6 (1.0 to 3.0) | 1.3 (0.7 to 1.5) | 14.4 (12.1 to 15.3) | 0 (0 to 0) | 100.00 (99.99 to 100.00) |
| mixsched-noshare † | 1.2 (0.8 to 1.7) | 0.5 (0.5 to 0.6) | 6.2 (5.7 to 6.4) | 1 (0 to 1) | 100.00 (99.99 to 100.00) |
| mixsched-nobatch † | 1.3 (1.0 to 1.7) | 0.5 (0.5 to 0.6) | 6.2 (5.7 to 6.5) | 0 (0 to 1) | 100.00 (99.99 to 100.00) |
| mixsched-lendall † | 1.2 (0.8 to 1.5) | 0.4 (0.4 to 0.5) | 3.4 (3.1 to 3.6) | 2 (2 to 3) | 100.00 (99.99 to 100.00) |
| mixsched-nolease † | 1.2 (0.8 to 1.6) | 0.5 (0.5 to 0.5) | 5.9 (5.3 to 6.4) | 1303 (1050 to 1501) | 100.00 (99.99 to 100.00) |
| mixsched-noevalfirst † | 1.4 (1.1 to 1.9) | 0.4 (0.4 to 0.5) | 5.3 (4.8 to 5.6) | 0 (0 to 1) | 100.00 (99.99 to 100.00) |

Marks fixed before the first run. Each needs at least 9 of 10 seeds on both windows (days 112 / days 84):

- PASS: MixSched has a lower eval queue p99 than bin packing. 10 / 10 of 10. †
- PASS: MixSched has a lower training slowdown than bin packing. 10 / 10 of 10. †
- FAIL: MixSched has a lower training slowdown than lending + binpack. 0 / 0 of 10. †
- FAIL: fragmentation-aware placement lowers the training slowdown. 7 / 10 of 10. †
- PASS: leases lower the GPU-hours lost. 10 / 10 of 10. †

## Fragmentation on the Alibaba GPU trace v2023 (FGD's workload-inflation experiment)

Tasks sampled with replacement from `openb_pod_list_default` (8,152 tasks: shared-GPU, whole-GPU and CPU-only) and placed one at a time on the 1,213 GPU nodes of `openb_node_list_gpu_node` with no departures; a task that does not fit is dropped. Mean of 10 sampling seeds. Unallocated GPU capacity at a given arrived demand is what fragmentation (and CPU, memory and GPU-model constraints) wasted.

| policy | unallocated at 80% arrived | at 90% | at 100% | at 120% |
|---|---|---|---|---|
| Random | 21.5% | 13.8% | 12.7% | 12.0% |
| Dot-product | 20.0% | 10.5% | 10.4% | 10.2% |
| GPU clustering | 20.0% | 10.0% | 8.5% | 8.3% |
| GPU packing | 20.0% | 10.0% | 8.4% | 8.2% |
| Best-fit | 20.0% | 10.0% | 7.7% | 7.6% |
| MixSched whole-GPU frag score | 20.0% | 10.0% | 8.4% | 8.3% |
| FGD | 20.0% | 10.0% | 5.3% | 5.2% |

Range over seeds at 100% arrived: Random 12.0 to 13.3; Dot-product 9.9 to 11.1; GPU clustering 8.1 to 8.8; GPU packing 8.1 to 8.9; Best-fit 7.5 to 7.9; MixSched whole-GPU frag score 8.1 to 8.7; FGD 5.1 to 5.7. All policies get the same task sequence per seed; FGD is lowest in 10 of 10 seeds.

At 100% arrived, FGD leaves 5.3% unallocated against 7.7% for the best baseline (Best-fit): 31% less capacity wasted.

## Real control plane: kube-scheduler with the MixSched plugin on KWOK fake GPU nodes

kube-apiserver and kube-scheduler v1.34.2, etcd 3.6.4 and KWOK 0.7.0, all built from source; no controller-manager (the benchmark creates the namespace's service account and removes the not-ready taint that the node lifecycle controller would). Nodes advertise 8 `nvidia.com/gpu` each. Each run fills the cluster to 90% of its GPUs with one job mix (55% single-GPU evals, small training jobs, 1-8-node training gangs of 8-GPU pods). Everything, including the benchmark client, shares one 2-vCPU VM. Attempt latency is kube-scheduler's `scheduling_attempt_duration_seconds` for successful attempts: from the start of the attempt through filtering, scoring, Permit (including a gang member's wait for the rest of its gang) and the bind call. Score p99 is the scoring extension point alone, all score plugins of the profile. pods/s counts bound pods over the time to the last bind. Mean over the workload seeds shown.

| nodes | scheduler | seeds | pods/s | attempt p50 ms | attempt p99 ms | Score p99 ms | GPU allocation | fragmentation | whole 8-GPU jobs that still fit | unscheduled pods |
|---|---|---|---|---|---|---|---|---|---|---|
| 1,000 | default | 3 | 168 | 28.6 | 524.1 | 8.35 | 55.4% | 1.000 | 0 | 347 |
| 1,000 | binpack | 3 | 235 | 55.4 | 689.3 | 7.82 | 90.1% | 0.004 | 99 | 0 |
| 1,000 | mixsched | 3 | 252 | 70.9 | 705.6 | 6.11 | 90.1% | 0.004 | 99 | 0 |

### Fidelity: the simulator's placement vs the real scheduler on the same job sequence

| nodes | policy | simulator fragmentation | KWOK fragmentation | simulator whole-node fits | KWOK whole-node fits |
|---|---|---|---|---|---|
| 1,000 | default / spread | 1.000 | 1.000 | 0 | 0 |
| 1,000 | binpack / binpack | 0.004 | 0.004 | 99 | 99 |
| 1,000 | mixsched / frag | 0.004 | 0.004 | 99 | 99 |

