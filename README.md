# MixSched

GPU scheduling for mixed training, evaluation and inference work: a **trace-driven simulator** that replays the public Acme job logs of Shanghai AI Lab's LLM clusters (Hu et al., NSDI '24) under five strategies (strict FIFO, bin packing, lending idle inference GPUs with spreading or with bin packing, MixSched) plus FGD's fragmentation experiment on the Alibaba GPU trace v2023, and a **kube-scheduler v1.34.2 plugin** (eval-first QueueSort, fragmentation-aware Score, PreFilter + Permit gang scheduling).
MixSched is eval-first ordering, fragmentation-aware placement, eval GPU sharing and adaptive batching, lending idle inference GPUs only to evals expected to finish before forecast demand returns, and checkpoint-aware reclaim; each can be switched off.

**Real job traces, simulated clusters.** Job sizes, types, submit times and runtimes are Acme's; placement, queueing, sharing, preemption and the inference fleet are simulated or synthetic. Model: [`docs/DESIGN.md`](docs/DESIGN.md). All tables: [`results/SUMMARY.md`](results/SUMMARY.md).

## Result: MixSched beats plain bin packing, but a simpler policy makes training jobs wait less

Lending idle inference GPUs to any job and packing tightly gives about half of MixSched's training slowdown (evals wait less on one window and about the same on the other) †. Its price is killing jobs when inference takes the GPUs back: about 1,000 to 2,000 GPU-hours lost in two weeks, against about 1 †.
† depends on MixSched or lending runs **measured before four simulator fixes of 25 Dec; not re-measured** (see Limits).

Two busy Seren fortnights on 200 general nodes plus a 48-node inference pool (Seren had 286 nodes; fewer raise the load). 10 replays with every submit time moved 0 to 60 s, same shifts for every policy. Median (lowest to highest):

| | eval queue p99, h | training queue p99, h | training slowdown | GPU-h lost | inference SLO |
|---|---|---|---|---|---|
| **days 112-126** (164,525 GPU jobs) | | | | | |
| bin packing | 6.2 (2.8 to 9.6) | 5.9 (3.2 to 8.3) | 46 (31 to 62) | 0 | 99.99% |
| lending + bin packing † | 2.0 (0.4 to 2.3) | 1.6 (0.7 to 2.1) | 13 (5 to 20) | 2,081 (1,272 to 2,666) | 99.65% |
| MixSched † | 1.8 (1.7 to 1.9) | 6.1 (2.4 to 6.4) | 29 (23 to 31) | 1 (0 to 2) | 99.99% |
| **days 84-98** (50,963 GPU jobs) | | | | | |
| bin packing | 3.3 (2.4 to 3.9) | 0.7 (0.6 to 0.8) | 8.8 (8.4 to 9.8) | 0 | 100% |
| lending + bin packing † | 0.9 (0.3 to 1.2) | 0.3 (0.3 to 0.3) | 2.7 (2.5 to 2.8) | 971 (805 to 1,187) | 99.64% |
| MixSched † | 1.3 (1.0 to 1.7) | 0.5 (0.5 to 0.6) | 6.2 (5.7 to 6.5) | 0 (0 to 1) | 100% |

Training slowdown is (finish - submit) / runtime, averaged over jobs; most of it comes from jobs under a minute, so read it as a ranking. Beating plain bin packing is mainly lending: bin packing keeps the 48 inference nodes reserved.

![Spread over 10 replays; MixSched and lending rows predate the 25 Dec simulator fixes](results/jitter.png)

Five statements fixed before the first shifted replay, each needing 9 of 10 replays on both windows (all †):

| statement | days 112 / 84 | |
|---|---|---|
| MixSched has a lower eval queue p99 than bin packing | 10 / 10 | pass |
| MixSched has a lower training slowdown than bin packing | 10 / 10 | pass |
| leases lower the GPU-hours lost (near true by construction) | 10 / 10 | pass |
| fragmentation-aware placement lowers the training slowdown | 7 / 10 | **fail** |
| MixSched has a lower training slowdown than lending + bin packing | 0 / 0 | **fail** |

One mechanism off at a time (all †):

- **Leases** do the most: without them reclaim kills about 1,300 to 2,100 GPU-hours of work. **Predictive reclaim:** SLO 99.99% or better with it, 99.6% without (one replay per window). Both are close to true by construction: the simulator gives them exact runtimes and exact future demand.
- **Lending only to evals is a mistake:** letting any job borrow gave a lower training slowdown in all 20 replays and lost at most 3.4 GPU-hours. The default is unchanged because it was the design tested.
- **Eval-first ordering** shortens the eval queue clearly on one window only and raised training slowdown in 19 of 20 replays. **Sharing** is unsettled: on days 112-126 it lowers slowdown with shifted submit times (29 against 49) and raises it with the original ones (25 against 14). **Batching** changed little on one window and nothing on the other. **Fragmentation-aware placement** always lowers fragmentation but lengthened the eval queue in every replay on days 112-126.

**Not validated: queueing on the real cluster.** At its 286 nodes the simulator shows almost no waiting, while the trace records an eval queue p99 of 1.2 h and mean training slowdown of 3.4 and 5.4. Compare policies; do not read predictions. An earlier README compared single replays, had no lending + bin packing row and called MixSched the best.

**Fractional GPUs and the real scheduler.** FGD's workload-inflation experiment (Weng et al., ATC '23, simulated): at 100% requested capacity FGD leaves 5.3% of GPUs unallocated against 7.7% for the best baseline (best-fit) and is lowest in all 10 seeds; MixSched's own score (8.4%) is no better than plain packing, as it models whole GPUs.
On 1,000 KWOK fake nodes (one 2-vCPU VM; pods bind but never run) the default scheduler stops at 55.4% GPU allocation, bin packing and MixSched reach 90.1%, MixSched places no better than bin packing and throughput ranges overlap (252 and 235 pods/s). The gang code changed after these runs and has not been compiled into kube-scheduler or timed since.

## Limits

- Four simulator bugs are **fixed in code on 25 Dec; numbers not re-measured**: restart overhead stacked on repeat preemption, eval and training queue p99 each ignored the wait and redone work after a kill (flattering lending + bin packing), and leases could run up to 300 s past predictive reclaim.
- Leases and reclaim know runtimes and inference demand exactly, so the lease and predictive-reclaim results are close to true by construction.
- The one closed-form check is M/M/1 (mean wait within 5%: 397 s against 400 s). An M/M/64 run missed the same 5% mark on 5 seeds (4.55 s against 4.85 s); 40 seeds gave 4.79 s. At this load 5 seeds have a standard error of about 4.5%, so that mark was too tight for 5 seeds. On 64 servers 20,000 waits match the first-come-first-served recursion exactly. Gangs, sharing and lending have no exact reference.
- A scheduling pass looks at no more than 3,000 pending runs, evals first under MixSched. Whether that ever hid training jobs was not counted, so MixSched's training wait may be partly an artefact.
- No fairness or anti-starvation rule (every named policy runs without a reservation), so wide gangs can be overtaken indefinitely.
- Sharing slows only the joining eval, by an assumed 1.3x with no measured source. MIG is not modelled.
- Not on Kubernetes: lending, leases, reclaim, running pods, more than 1,000 nodes, Kueue, native gang scheduling. A gang is not guaranteed to bind whole. CI does not run the KWOK benchmark.

## Quick start

```bash
git clone --depth 1 https://github.com/InternLM/AcmeTrace /tmp/AcmeTrace
cp /tmp/AcmeTrace/data/job_trace/trace_*.csv data/
go build -o bin/mixsched ./cmd/mixsched && go test -race ./...

./bin/mixsched -trace data/trace_seren.csv -from-day 112 -days 14 -nodes 200 \
    -policies fifo,binpack,kueue-binpack,mixsched,mixsched-nofrag,mixsched-nolease
./bin/mixsched fgd -seeds 10 -out results/fgd.jsonl     # Alibaba v2023 (data/alibaba is included)
bench/run_all.sh      # every simulator result in results/ (hours: 180 of the replays have shifted submit times)

bench/k8s/build.sh    # kube-apiserver, kubectl, kube-scheduler + plugin, driver (Kubernetes v1.34.2 checkout)
bench/k8s/fetch.sh    # etcd 3.6.4 and KWOK 0.7.0 from source
bench/k8s/run.sh      # KWOK benchmark and the simulator side of the fidelity check (about 40 minutes)
python3 bench/plot.py results/runs.jsonl results
```
