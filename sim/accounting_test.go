package sim

import (
	"testing"

	"mixsched/trace"
)

// A restart that was not finished is not owed twice.
func TestRestartOverheadDoesNotStack(t *testing.T) {
	s := New(cfgNoInfer(), Policies["mixsched"], "t", 1)
	r := s.newRun(trace.Training, 8, 1, 10000, 0)
	for _, stop := range []float64{100, 200} { // twice, 100 s after a (re)start
		pl, _ := s.place(r, nil)
		s.startRun(r, pl, false)
		s.now = stop
		s.preempt(r)
	}
	pl, _ := s.place(r, nil)
	s.startRun(r, pl, false)
	if left := r.finishAt - s.now; left != 10000+s.Cfg.RestartOverhead {
		t.Errorf("remaining run time %v, want %v", left, 10000+s.Cfg.RestartOverhead)
	}
	// wasted: the two 100 s segments and the one reload still to come
	if want := (100 + 100 + s.Cfg.RestartOverhead) * 8; s.lostGPUSec != want {
		t.Errorf("lost %v GPU-s, want %v", s.lostGPUSec, want)
	}
	// past a checkpoint: 1800 s are saved, 300 of them were the reload
	s.now += 1850
	s.preempt(r)
	if left := r.reload + r.work; left != 10000-1500+s.Cfg.RestartOverhead {
		t.Errorf("remaining after a checkpoint %v", left)
	}
}

// An eval killed by reclaim waits and redoes its work: both are queueing delay.
func TestEvalDelayCountsTheKill(t *testing.T) {
	s := New(cfgNoInfer(), Policies["binpack"], "t", 1)
	j := job(0, trace.Eval, 0, 1, 1000, "u")
	s.submit(&j)
	s.schedule()
	r := s.onlyRunning()
	s.now = 400
	s.preempt(r)
	s.now = 500
	s.schedule()
	s.now = r.finishAt
	s.finish(r)
	if len(s.evalDelays) != 1 || s.evalDelays[0] != 500 {
		t.Fatalf("delays %v, want [500]: 400 s redone and 100 s requeued", s.evalDelays)
	}
}

func (s *Sim) onlyRunning() *run {
	for r := range s.active {
		if r.class != trace.Inference {
			return r
		}
	}
	return nil
}

// An eval given the longest lease there is at its start time is never
// reclaimed, with and without predictive reclaim.
func TestLeaseEndsBeforeReclaim(t *testing.T) {
	c := DefaultConfig()
	c.InferPeakGPUs, c.SharePenalty = 8, 1 // one inference node and nothing else
	for _, predict := range []bool{true, false} {
		f := Policies["mixsched"]
		f.ShareEval, f.BatchEval, f.PredictiveReclaim = false, false, predict
		granted := 0
		for start := 0.0; start < 86400; start += 137 {
			probe := New(c, f, "t", 0)
			probe.now = start
			h := probe.lendHorizon(1)
			if h == 0 {
				continue
			}
			s := New(c, f, "t", 0)
			res := s.Run([]trace.Job{job(0, trace.Eval, start, 1, h, "u")}, start+h+600)
			if len(s.evalDelays) == 1 && s.evalDelays[0] == 0 {
				granted++
			}
			if res.Preemptions != 0 {
				t.Fatalf("predict=%v: a %v s lease granted at t=%v was reclaimed", predict, h, start)
			}
		}
		if granted < 100 {
			t.Fatalf("predict=%v: only %d leases granted", predict, granted)
		}
	}
}

// A training job killed by reclaim waits again: that is queueing delay too.
func TestTrainingDelayCountsTheKill(t *testing.T) {
	s := New(cfgNoInfer(), Policies["binpack"], "t", 1)
	j := job(0, trace.Training, 0, 8, 10000, "u")
	s.submit(&j)
	s.schedule()
	r := s.onlyRunning()
	s.now = 400
	s.preempt(r)
	s.now = 500
	s.schedule()
	s.now = r.finishAt
	s.finish(r)
	// 400 s redone, 100 s requeued, 300 s of restart
	if len(s.trainDelays) != 1 || s.trainDelays[0] != 800 {
		t.Fatalf("delays %v, want [800]", s.trainDelays)
	}
}
