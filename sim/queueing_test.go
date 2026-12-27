package sim

import (
	"container/heap"
	"math"
	"math/rand/v2"
	"sort"
	"testing"

	"mixsched/trace"
)

// The simulator against queueing theory: Poisson arrivals, exponential
// runtimes and 1-GPU jobs on one GPU is an M/M/1 queue, whose mean wait is
// rho / (mu - lambda). It exercises the event loop and the queue, not gangs,
// sharing or lending. Pass mark, set before the first run: the mean over 5
// seeds of 200,000 jobs is within 5%.
func TestMeanWaitMatchesMM1(t *testing.T) {
	const jobs, seeds, service = 200000, 5, 100.0
	const rho = 0.8
	lambda := rho / service
	want := rho / (1/service - lambda)

	cfg := DefaultConfig()
	cfg.GPUsPer, cfg.InferPeakGPUs = 1, 1
	got := 0.0
	for seed := range uint64(seeds) {
		rng := rand.New(rand.NewPCG(seed, 1))
		js := make([]trace.Job, jobs)
		at := 0.0
		for i := range js {
			at += rng.ExpFloat64() / lambda
			js[i] = job(i, trace.Debug, at, 1, rng.ExpFloat64()*service, "u")
		}
		s := New(cfg, Policies["binpack"], "binpack", 1)
		if r := s.Run(js, at); r.Finished != jobs {
			t.Fatalf("%d of %d jobs finished", r.Finished, jobs)
		}
		got += mean(s.debugDelays) / seeds
	}
	t.Logf("mean wait %.2f s, theory %.2f s", got, want)
	if math.Abs(got/want-1) > 0.05 {
		t.Errorf("mean wait %.2f s, theory %.2f s", got, want)
	}
}

type fh []float64

func (h fh) Len() int           { return len(h) }
func (h fh) Less(i, j int) bool { return h[i] < h[j] }
func (h fh) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *fh) Push(x any)        { *h = append(*h, x.(float64)) }
func (h *fh) Pop() any          { o := *h; x := o[len(o)-1]; *h = o[:len(o)-1]; return x }

// Job by job against the first-come-first-served recursion on 64 servers.
func TestWaitsMatchFCFSRecursion(t *testing.T) {
	cfg := DefaultConfig()
	cfg.InferPeakGPUs = 1
	rng := rand.New(rand.NewPCG(0, 1))
	const n = 20000
	js := make([]trace.Job, n)
	want := make([]float64, n)
	free := make(fh, 64)
	at, sum := 0.0, 0.0
	for i := range js {
		at += rng.ExpFloat64() / 0.576
		d := rng.ExpFloat64() * 100
		js[i] = job(i, trace.Debug, at, 1, d, "u")
		start := math.Max(at, free[0])
		want[i] = start - at
		sum += want[i]
		free[0] = start + d
		heap.Fix(&free, 0)
	}
	s := New(cfg, Policies["binpack"], "binpack", 8)
	s.Run(js, at)
	got := append([]float64(nil), s.debugDelays...)
	sort.Float64s(got)
	sort.Float64s(want)
	for i := range want {
		if math.Abs(got[i]-want[i]) > 1e-6 {
			t.Fatalf("wait %d: %v, want %v", i, got[i], want[i])
		}
	}
	t.Logf("%d waits equal, mean %.3f", n, sum/n)
}
