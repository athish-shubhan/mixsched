package sim

import (
	"math"
	"math/rand/v2"
	"sort"

	"mixsched/trace"
)

// Workload inflation on the Alibaba GPU trace v2023, the experiment of the
// FGD paper (Weng et al., ATC '23, section 6): tasks are sampled from the
// trace with replacement and placed one at a time on the 1,213-node cluster,
// with no departures, until the arrived GPU demand reaches 130% of capacity.
// A task that cannot be placed is dropped. The metric is the share of GPU
// capacity left unallocated as the arrived demand grows.
//
// GPUs are tracked in milli-GPUs: a task asks for one GPU share (1-1000
// milli, GPU sharing) or for k whole GPUs.
//
// FGD (sections 3.2 and 4.2): for a node n and the target workload M, the
// fragment of n for a task m is the idle GPU capacity that m cannot use there:
//
//	case 1, m does not fit on n: all of it;
//	case 2, m fits: the GPUs whose idle share is below what m needs;
//	case 3, m asks for no GPU: all of it.
//
// F_n(M) = sum_m p_m F_n(m), over the distinct requests in the trace. Each
// task goes to the node and GPU where F_n(M) grows the least.
//
// The other policies follow section 6.1, including its three extensions: a
// node's GPUs are summed into one dimension, a shared task takes the GPU with
// the least remaining share that fits, and resources are divided by the
// largest node's capacity. The paper leaves some choices open; they are marked
// "our choice" below.

type aliNode struct {
	cpu, mem int64   // free
	gpu      []int64 // free milli per GPU
	model    string
	tasks    int
	same     map[int]int // tasks per number of GPUs asked for (0 = shared), for clustering
	frag     float64
	delta    map[int]aliChoice // FGD's answer per request, until the node changes
}

type aliChoice struct {
	gpu   int
	delta float64
}

type aliClass struct {
	gpus  int   // whole GPUs (0 for shared)
	milli int64 // share of one GPU for shared tasks
	cpu   int64
	mem   int64
	p     float64
}

// aliWorkload is the target workload M.
type aliWorkload struct {
	gpu   []aliClass // tasks that ask for a GPU
	noGPU float64    // popularity of all tasks that do not (case 3 treats them alike)
}

type aliRequest struct {
	cpu, mem int64
	gpus     int
	milli    int64
}

func requestOf(p trace.AliPod) aliRequest {
	return aliRequest{p.CPUMilli, p.MemMiB, p.NumGPU, p.GPUMilli}
}

func isShared(p trace.AliPod) bool { return p.NumGPU == 1 && p.GPUMilli < 1000 }

// targetWorkload is every distinct request in the trace with its popularity.
// GPU model constraints are not part of it, as in the paper's formula.
func targetWorkload(pods []trace.AliPod) aliWorkload {
	count := map[aliRequest]int{}
	var w aliWorkload
	for _, p := range pods {
		if p.NumGPU == 0 {
			w.noGPU += 1 / float64(len(pods))
			continue
		}
		count[requestOf(p)]++
	}
	keys := make([]aliRequest, 0, len(count))
	for k := range count {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { // map order is random and sums of floats depend on order
		a, b := keys[i], keys[j]
		if a.gpus != b.gpus {
			return a.gpus < b.gpus
		}
		if a.milli != b.milli {
			return a.milli < b.milli
		}
		if a.cpu != b.cpu {
			return a.cpu < b.cpu
		}
		return a.mem < b.mem
	})
	for _, k := range keys {
		c := aliClass{gpus: k.gpus, milli: k.milli, cpu: k.cpu, mem: k.mem, p: float64(count[k]) / float64(len(pods))}
		if k.gpus == 1 && k.milli < 1000 {
			c.gpus = 0
		}
		w.gpu = append(w.gpu, c)
	}
	return w
}

func sum(gpu []int64) int64 {
	var s int64
	for _, g := range gpu {
		s += g
	}
	return s
}

func fullyFree(gpu []int64) int {
	c := 0
	for _, g := range gpu {
		if g == 1000 {
			c++
		}
	}
	return c
}

func modelOK(spec []string, model string) bool {
	if len(spec) == 0 {
		return true
	}
	for _, s := range spec {
		if s == model {
			return true
		}
	}
	return false
}

// fragFor is F_n(m) in milli-GPUs for a task that asks for a GPU.
func fragFor(cpu, mem int64, gpu []int64, m aliClass) float64 {
	need, fits := m.milli, false
	var idle, tooSmall int64
	full := 0
	for _, g := range gpu {
		idle += g
		if g < need {
			tooSmall += g
		} else {
			fits = true
			full++ // for whole-GPU tasks need is 1000
		}
	}
	if m.gpus > 0 {
		fits = full >= m.gpus
	}
	if cpu < m.cpu || mem < m.mem || !fits {
		return float64(idle)
	}
	return float64(tooSmall)
}

func (w aliWorkload) frag(cpu, mem int64, gpu []int64) float64 {
	f := w.noGPU * float64(sum(gpu))
	for _, m := range w.gpu {
		f += m.p * fragFor(cpu, mem, gpu, m)
	}
	return f
}

// take removes the task's GPUs: GPU g for a shared task, else the first
// NumGPU free ones.
func take(gpu []int64, p trace.AliPod, g int) {
	if isShared(p) {
		gpu[g] -= p.GPUMilli
		return
	}
	left := p.NumGPU
	for i := range gpu {
		if left > 0 && gpu[i] == 1000 {
			gpu[i] = 0
			left--
		}
	}
}

func fits(n *aliNode, p trace.AliPod) bool {
	if n.cpu < p.CPUMilli || n.mem < p.MemMiB || !modelOK(p.Spec, n.model) {
		return false
	}
	switch {
	case p.NumGPU == 0:
		return true
	case isShared(p):
		return tightest(n.gpu, p.GPUMilli) >= 0
	}
	return fullyFree(n.gpu) >= p.NumGPU
}

// tightest is the GPU with the least remaining share that still fits, or -1.
func tightest(gpu []int64, need int64) int {
	best := -1
	for g, free := range gpu {
		if free >= need && (best < 0 || free < gpu[best]) {
			best = g
		}
	}
	return best
}

// fgdChoice is the smallest growth of the node's fragmentation, and the GPU
// that gives it.
func fgdChoice(n *aliNode, p trace.AliPod, w aliWorkload) aliChoice {
	after := make([]int64, len(n.gpu))
	try := func(g int) float64 {
		copy(after, n.gpu)
		take(after, p, g)
		return w.frag(n.cpu-p.CPUMilli, n.mem-p.MemMiB, after) - n.frag
	}
	if !isShared(p) {
		return aliChoice{-1, try(-1)}
	}
	best := aliChoice{-1, math.Inf(1)}
	for g, free := range n.gpu {
		if free < p.GPUMilli {
			continue
		}
		if d := try(g); d < best.delta-1e-9 {
			best = aliChoice{g, d}
		}
	}
	return best
}

// largest is the capacity of the biggest node in each dimension.
type largest struct{ cpu, mem, gpu float64 }

// score: the lowest wins. The second value breaks ties; what is still equal is
// decided at random.
func score(policy string, n *aliNode, p trace.AliPod, max largest) (float64, float64) {
	idle := float64(sum(n.gpu))
	bestfit := float64(n.cpu)/max.cpu + float64(n.mem)/max.mem + idle/max.gpu
	switch policy {
	case "random":
		return 0, 0
	case "bestfit":
		return bestfit, 0
	case "dotprod":
		gpu := float64(p.NumGPU) * 1000
		if isShared(p) {
			gpu = float64(p.GPUMilli)
		}
		return float64(n.cpu)/max.cpu*float64(p.CPUMilli)/max.cpu + float64(n.mem)/max.mem*float64(p.MemMiB)/max.mem + idle/max.gpu*gpu/max.gpu, 0
	}
	if p.NumGPU == 0 { // the two GPU policies say nothing about CPU tasks; our choice: best-fit
		return bestfit, 0
	}
	switch policy {
	case "packing": // occupied GPUs, then idle GPUs on occupied nodes, then idle nodes
		tier := 2.0
		if n.tasks > 0 {
			tier = 1
		}
		if isShared(p) && n.gpu[tightest(n.gpu, p.GPUMilli)] < 1000 {
			tier = 0
		}
		return tier, idle // our choice within a tier: least idle GPU
	case "clustering": // where most tasks with the same GPU request are
		return -float64(n.same[clusterKey(p)]), idle // our choice for ties: least idle GPU
	case "mixsched": // the whole-GPU score of this repo's placement
		if isShared(p) {
			if g := n.gpu[tightest(n.gpu, p.GPUMilli)]; g < 1000 {
				return -1000, float64(g)
			}
			return FragDeltaMilli(fullyFree(n.gpu), 1), idle
		}
		return FragDeltaMilli(fullyFree(n.gpu), p.NumGPU), idle
	}
	panic("unknown policy " + policy)
}

func clusterKey(p trace.AliPod) int {
	if isShared(p) {
		return 0
	}
	return p.NumGPU
}

type InflationPoint struct {
	Arrived     float64 `json:"arrived_pct"`     // arrived GPU demand, % of capacity
	Unallocated float64 `json:"unallocated_pct"` // GPU capacity not allocated, %
	Failed      float64 `json:"failed_pct"`      // GPU demand of dropped tasks, % of capacity
}

type InflationResult struct {
	Policy  string           `json:"policy"`
	Seed    uint64           `json:"seed"`
	GPUs    int              `json:"gpus"`
	Points  []InflationPoint `json:"points"`
	Placed  int              `json:"tasks_placed"`
	Dropped int              `json:"tasks_dropped"`
}

// Policies of the inflation experiment.
var InflationPolicies = []string{"random", "dotprod", "clustering", "packing", "bestfit", "mixsched", "fgd"}

// Inflate runs one inflation experiment. The task sequence depends only on the
// seed, so policies can be compared seed by seed.
func Inflate(policy string, nodesIn []trace.AliNode, pods []trace.AliPod, seed uint64, maxArrived float64) InflationResult {
	tasks := rand.New(rand.NewPCG(seed, 0x6a09e667))
	coin := rand.New(rand.NewPCG(seed, 0xbb67ae85))
	w := targetWorkload(pods)
	nodes := make([]*aliNode, len(nodesIn))
	var capMilli int64
	var max largest
	for i, n := range nodesIn {
		g := make([]int64, n.GPUs)
		for j := range g {
			g[j] = 1000
		}
		nodes[i] = &aliNode{cpu: n.CPUMilli, mem: n.MemMiB, gpu: g, model: n.Model, same: map[int]int{}, delta: map[int]aliChoice{}}
		nodes[i].frag = w.frag(n.CPUMilli, n.MemMiB, g)
		capMilli += int64(n.GPUs) * 1000
		max = largest{math.Max(max.cpu, float64(n.CPUMilli)), math.Max(max.mem, float64(n.MemMiB)), math.Max(max.gpu, float64(n.GPUs)*1000)}
	}
	request := map[aliRequest]int{} // small numbers for the cache
	for _, p := range pods {
		if _, ok := request[requestOf(p)]; !ok {
			request[requestOf(p)] = len(request)
		}
	}
	res := InflationResult{Policy: policy, Seed: seed, GPUs: int(capMilli / 1000)}
	var arrived, allocated, failed int64
	step := 1
	for float64(arrived)/float64(capMilli) < maxArrived {
		p := pods[tasks.IntN(len(pods))]
		demand := int64(p.NumGPU) * 1000
		if isShared(p) {
			demand = p.GPUMilli
		}
		arrived += demand
		id := request[requestOf(p)]
		var best *aliNode
		bestA, bestB, bestGPU, ties := math.Inf(1), math.Inf(1), -1, 0
		for _, n := range nodes {
			if !fits(n, p) {
				continue
			}
			var a, b float64
			g := -1
			if policy == "fgd" {
				c, ok := n.delta[id]
				if !ok {
					c = fgdChoice(n, p, w)
					n.delta[id] = c
				}
				a, g = c.delta, c.gpu
			} else {
				a, b = score(policy, n, p, max)
				if isShared(p) {
					g = tightest(n.gpu, p.GPUMilli)
				}
			}
			switch {
			case a < bestA-1e-9 || (a <= bestA+1e-9 && b < bestB-1e-9):
				best, bestA, bestB, bestGPU, ties = n, a, b, g, 1
			case a <= bestA+1e-9 && b <= bestB+1e-9:
				ties++
				if coin.IntN(ties) == 0 {
					best, bestGPU = n, g
				}
			}
		}
		if best == nil {
			failed += demand
			res.Dropped++
		} else {
			best.cpu -= p.CPUMilli
			best.mem -= p.MemMiB
			take(best.gpu, p, bestGPU)
			best.tasks++
			if p.NumGPU > 0 {
				best.same[clusterKey(p)]++
			}
			if policy == "fgd" {
				best.frag = w.frag(best.cpu, best.mem, best.gpu)
				clear(best.delta)
			}
			allocated += demand
			res.Placed++
		}
		for ; float64(step)*0.05 <= maxArrived+1e-9 && float64(arrived)/float64(capMilli) >= float64(step)*0.05; step++ {
			res.Points = append(res.Points, InflationPoint{Arrived: float64(5 * step), Unallocated: 100 * (1 - float64(allocated)/float64(capMilli)),
				Failed: 100 * float64(failed) / float64(capMilli)})
		}
	}
	return res
}

// FragDeltaMilli is MixSched's whole-GPU fragDelta on a node's count of
// fully free GPUs (nodes in this trace have 1, 2, 4 or 8 GPUs).
func FragDeltaMilli(fullyFree, take int) float64 { return fragDeltaFor(fullyFree, take) }
