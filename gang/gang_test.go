package gang

import (
	"math/rand/v2"
	"testing"
)

func TestSlotsDoNotAddUpAcrossNodes(t *testing.T) {
	for _, c := range []struct {
		free []int64
		per  int64
		want int
	}{
		{[]int64{8, 8, 7}, 8, 2},
		{[]int64{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, 8, 0}, // 32 GPUs free, no room for one pod
		{[]int64{8, 3}, 2, 5},
		{[]int64{-1, 0}, 1, 0},
	} {
		if got := Slots(c.free, c.per); got != c.want {
			t.Errorf("Slots(%v, %d) = %d, want %d", c.free, c.per, got, c.want)
		}
	}
}

func TestNext(t *testing.T) {
	for _, c := range []struct {
		why          string
		size, placed int
		free         []int64
		want         Step
	}{
		{"first of three, room for all", 3, 0, []int64{8, 8, 8}, Hold},
		{"room for two of three", 3, 0, []int64{8, 8, 4}, GiveUp},
		{"last one", 3, 2, []int64{8}, Go},
		{"last one, no room", 3, 2, []int64{4, 4}, GiveUp},
	} {
		if got := Next(c.size, c.placed, c.free, 8); got != c.want {
			t.Errorf("%s: %v, want %v", c.why, got, c.want)
		}
	}
}

// contend is a small model of the scheduler: four free nodes of 8 GPUs, half of
// four others, and two gangs of three 8-GPU pods that are tried in random order.
// The half nodes are the point: they add 16 free GPUs that no pod here can use.
// It returns how often a waiting reservation had to time out before the first
// gang was complete, or -1 if none was after 50 rounds. old is the previous
// rule: count free GPUs in the whole cluster, and never give reservations back
// before the timeout.
func contend(r *rand.Rand, old bool) int {
	const nodes, size, timeout = 4, 3, 30
	type pod struct{ gang, node, since int }
	free := []int64{8, 8, 8, 8, 4, 4, 4, 4}
	pods := make([]*pod, 0, 2*size)
	for i := range 2 * size {
		pods = append(pods, &pod{gang: i % 2, node: -1})
	}
	timeouts := 0
	release := func(p *pod) { free[p.node], p.node = 8, -1 }
	for now := 0; now < 50*timeout; now++ {
		for _, p := range pods {
			if p.node >= 0 && now-p.since >= timeout {
				timeouts++
				for _, q := range pods { // the new plugin rejects the whole gang
					if q == p || (!old && q.gang == p.gang && q.node >= 0) {
						release(q)
					}
				}
			}
		}
		var queue []*pod // a placed pod waits at Permit, not in the queue
		for _, q := range pods {
			if q.node < 0 {
				queue = append(queue, q)
			}
		}
		if len(queue) == 0 {
			continue
		}
		p := queue[r.IntN(len(queue))]
		placed := 0
		for _, q := range pods {
			if q.gang == p.gang && q.node >= 0 {
				placed++
			}
		}
		step := Next(size, placed, free, 8)
		if old && step == GiveUp && Slots(free, 8) > 0 && int64(size-placed)*8 <= sum(free) {
			step = Hold
		}
		switch step {
		case Go:
			return timeouts
		case Hold:
			for n := range nodes {
				if free[n] >= 8 {
					free[n], p.node, p.since = 0, n, now
					break
				}
			}
		case GiveUp:
			for _, q := range pods {
				if !old && q.gang == p.gang && q.node >= 0 {
					release(q)
				}
			}
		}
	}
	return -1
}

func sum(xs []int64) int64 {
	var s int64
	for _, x := range xs {
		s += x
	}
	return s
}

func TestTwoHalfPlacedGangsDoNotBlockEachOther(t *testing.T) {
	waited := 0
	for seed := range uint64(2000) {
		if n := contend(rand.New(rand.NewPCG(seed, 1)), false); n != 0 {
			t.Fatalf("seed %d: %d timeouts before one gang was complete", seed, n)
		}
		if contend(rand.New(rand.NewPCG(seed, 1)), true) != 0 {
			waited++
		}
	}
	if waited == 0 {
		t.Fatal("the old rule never had to wait either: this test proves nothing")
	}
	t.Logf("old rule: waited for a timeout in %d of 2,000 runs, new rule: in none", waited)
}
