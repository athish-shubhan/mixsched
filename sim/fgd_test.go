package sim

import (
	"math"
	"testing"

	"mixsched/trace"
)

func synthAli() ([]trace.AliNode, []trace.AliPod) {
	var ns []trace.AliNode
	for i := 0; i < 60; i++ {
		ns = append(ns, trace.AliNode{Name: "n", CPUMilli: 96000, MemMiB: 393216, GPUs: 8, Model: "G2"})
	}
	ps := []trace.AliPod{
		{CPUMilli: 4000, MemMiB: 8192, NumGPU: 1, GPUMilli: 300},
		{CPUMilli: 4000, MemMiB: 8192, NumGPU: 1, GPUMilli: 500},
		{CPUMilli: 4000, MemMiB: 8192, NumGPU: 1, GPUMilli: 700},
		{CPUMilli: 8000, MemMiB: 16384, NumGPU: 1, GPUMilli: 1000},
		{CPUMilli: 32000, MemMiB: 65536, NumGPU: 4, GPUMilli: 1000},
		{CPUMilli: 64000, MemMiB: 131072, NumGPU: 8, GPUMilli: 1000},
	}
	return ns, ps
}

func TestInflationRunsAndFGDHelps(t *testing.T) {
	ns, ps := synthAli()
	var fgd, rnd float64
	for seed := uint64(1); seed <= 3; seed++ {
		f := Inflate("fgd", ns, ps, seed, 1.0)
		r := Inflate("random", ns, ps, seed, 1.0)
		if len(f.Points) == 0 || f.Placed == 0 {
			t.Fatalf("no progress: %+v", f)
		}
		// unallocated never increases as work arrives
		for i := 1; i < len(f.Points); i++ {
			if f.Points[i].Unallocated > f.Points[i-1].Unallocated+1e-9 {
				t.Fatalf("unallocated went up: %+v", f.Points)
			}
		}
		fgd += f.Points[len(f.Points)-1].Unallocated
		rnd += r.Points[len(r.Points)-1].Unallocated
	}
	if fgd >= rnd {
		t.Fatalf("FGD left %.1f%% unallocated, random %.1f%%", fgd/3, rnd/3)
	}
	t.Logf("unallocated at 100%% arrived: fgd %.1f%%, random %.1f%%", fgd/3, rnd/3)
}

func TestFillPolicies(t *testing.T) {
	sp, fr := Fill("spread", 200, 0.9, 1), Fill("frag", 200, 0.9, 1)
	if fr.Fragmentation >= sp.Fragmentation {
		t.Fatalf("frag-aware placement fragments more than spreading: %.3f vs %.3f", fr.Fragmentation, sp.Fragmentation)
	}
	if fr.WholeNodeFit < sp.WholeNodeFit {
		t.Fatalf("whole-node fits: frag %d < spread %d", fr.WholeNodeFit, sp.WholeNodeFit)
	}
}

func node(cpu, mem int64, gpu ...int64) *aliNode {
	return &aliNode{cpu: cpu, mem: mem, gpu: gpu, same: map[int]int{}}
}

func shared(milli int64) trace.AliPod { return trace.AliPod{NumGPU: 1, GPUMilli: milli} }

// The worked example of the paper (section 4.2, figure 8): GPUs with 0.5 and 1
// idle, tasks of 0.3, 0.5 and 0.7 with equal popularity.
func TestFGDFollowsThePapersExample(t *testing.T) {
	tasks := []trace.AliPod{shared(300), shared(500), shared(700)}
	w := targetWorkload(tasks)
	n := node(0, 0, 500, 1000)
	n.frag = w.frag(0, 0, n.gpu)
	if math.Abs(n.frag-500.0/3) > 1e-6 {
		t.Fatalf("fragmentation %.1f, the paper says 0.5 x 1/3", n.frag)
	}
	for i, wantGPU := range []int{1, 0, 1} {
		c := fgdChoice(n, tasks[i], w)
		if c.gpu != wantGPU {
			t.Fatalf("task %d goes to GPU %d, want %d", i, c.gpu, wantGPU)
		}
		take(n.gpu, tasks[i], c.gpu)
		n.frag = w.frag(0, 0, n.gpu)
	}
	if n.gpu[0] != 0 || n.gpu[1] != 0 {
		t.Fatalf("left %v, the example ends with both GPUs full", n.gpu)
	}
}

func TestFragmentCases(t *testing.T) {
	gpu := []int64{1000, 1000, 500, 250} // the paper's example node, section 3.2
	for _, c := range []struct {
		name string
		m    aliClass
		want float64
	}{
		{"needs two GPUs: the partial ones are fragments", aliClass{gpus: 2, milli: 1000, cpu: 8}, 750},
		{"needs 0.3: only the 0.25 is", aliClass{milli: 300, cpu: 8}, 250},
		{"needs three GPUs: does not fit, all is", aliClass{gpus: 3, milli: 1000, cpu: 8}, 2750},
		{"not enough CPU: all is", aliClass{milli: 300, cpu: 9}, 2750},
	} {
		if got := fragFor(8, 0, gpu, c.m); got != c.want {
			t.Errorf("%s: %v, want %v", c.name, got, c.want)
		}
	}
	w := targetWorkload([]trace.AliPod{{NumGPU: 0}, {NumGPU: 0}, {NumGPU: 0}, shared(100)})
	if got := w.frag(8, 0, gpu); got != 0.75*2750 {
		t.Errorf("three of four tasks need no GPU, for them all idle GPU is a fragment: %v, want %v", got, 0.75*2750)
	}
}

// Which of two nodes each policy of section 6.1 takes.
func TestBaselinesChooseAsThePaperSays(t *testing.T) {
	big := largest{cpu: 100, mem: 100, gpu: 8000}
	busy := func(n *aliNode, tasks int, same map[int]int) *aliNode {
		n.tasks = tasks
		if same != nil {
			n.same = same
		}
		return n
	}
	cpuTask := trace.AliPod{CPUMilli: 10, MemMiB: 10, NumGPU: 1, GPUMilli: 1000}
	for _, c := range []struct {
		policy, why string
		p           trace.AliPod
		win, lose   *aliNode
	}{
		{"bestfit", "least remaining resources", cpuTask, node(20, 20, 1000), node(80, 80, 1000)},
		{"bestfit", "remaining is not divided by the node's own size", cpuTask, node(20, 20, 1000), node(20, 20, 1000, 1000)},
		{"dotprod", "smallest product", cpuTask, node(20, 20, 1000), node(80, 80, 1000)},
		{"packing", "an occupied GPU before an idle one", shared(300), busy(node(9, 9, 500, 1000, 1000), 1, nil), busy(node(9, 9, 1000), 1, nil)},
		{"packing", "an occupied node before an idle one", shared(300), busy(node(9, 9, 1000, 1000), 1, nil), node(9, 9, 1000)},
		{"packing", "also for whole GPUs", cpuTask, busy(node(20, 20, 1000, 1000), 1, nil), node(20, 20, 1000)},
		{"clustering", "next to tasks with the same request", cpuTask, busy(node(20, 20, 1000, 1000), 2, map[int]int{1: 2}), busy(node(20, 20, 1000), 3, map[int]int{0: 3})},
		{"clustering", "shared tasks of any size are one group", shared(700), busy(node(9, 9, 1000), 1, map[int]int{0: 1}), busy(node(9, 9, 1000), 1, map[int]int{1: 1})},
	} {
		a1, b1 := score(c.policy, c.win, c.p, big)
		a2, b2 := score(c.policy, c.lose, c.p, big)
		if a1 > a2 || (a1 == a2 && b1 >= b2) {
			t.Errorf("%s: %s: got (%v, %v) against (%v, %v)", c.policy, c.why, a1, b1, a2, b2)
		}
	}
	if g := tightest([]int64{1000, 400, 300, 200}, 300); g != 2 {
		t.Errorf("a shared task of 0.3 takes GPU %d, want the one with exactly 0.3 left", g)
	}
}

// The same seed gives the same result, and every policy must
// see the same tasks.
func TestInflationIsRepeatableAndPaired(t *testing.T) {
	ns, ps := synthAli()
	ps = append(ps, trace.AliPod{CPUMilli: 16000, MemMiB: 8192})
	for _, p := range InflationPolicies {
		a, b := Inflate(p, ns, ps, 7, 1.1), Inflate(p, ns, ps, 7, 1.1)
		if a.Placed != b.Placed || a.Points[len(a.Points)-1] != b.Points[len(b.Points)-1] {
			t.Errorf("%s: two runs with one seed differ", p)
		}
		if r := Inflate("random", ns, ps, 7, 1.1); r.Placed+r.Dropped != a.Placed+a.Dropped {
			t.Errorf("%s saw %d tasks, random %d", p, a.Placed+a.Dropped, r.Placed+r.Dropped)
		}
	}
}
