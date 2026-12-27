package plugin

import (
	"context"
	"testing"
	"time"

	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework"
)

func TestFragDeltaPrefersHoles(t *testing.T) {
	// A 1-GPU job should go where it fills a hole, not break a free node.
	if !(FragDelta(1, 1) < FragDelta(3, 1) && FragDelta(3, 1) < FragDelta(8, 1)) {
		t.Fatalf("unexpected order: %v %v %v", FragDelta(1, 1), FragDelta(3, 1), FragDelta(8, 1))
	}
	// Filling a node exactly strands nothing.
	if d := FragDelta(4, 4); d > 0 {
		t.Fatalf("exact fit should not add stranded GPUs, got %v", d)
	}
}

func qpi(class string, ts time.Time) fwk.QueuedPodInfo {
	p := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: class, Labels: map[string]string{LabelClass: class}}}
	pi, _ := framework.NewPodInfo(p)
	return &framework.QueuedPodInfo{PodInfo: pi, Timestamp: ts}
}

func TestEvalFirst(t *testing.T) {
	m := &MixSched{}
	now := time.Now()
	if !m.Less(qpi("eval", now.Add(time.Minute)), qpi("train", now)) {
		t.Fatal("a later eval should still sort before training")
	}
	if !m.Less(qpi("train", now), qpi("train", now.Add(time.Second))) {
		t.Fatal("same class: arrival order")
	}
}

type fakeWaiting struct {
	framework.WaitingPod
	pod      *v1.Pod
	rejected bool
}

func (w *fakeWaiting) GetPod() *v1.Pod       { return w.pod }
func (w *fakeWaiting) Reject(string, string) { w.rejected = true }

type fakeHandle struct {
	framework.Handle
	waiting []*fakeWaiting
}

func (h *fakeHandle) IterateOverWaitingPods(f func(framework.WaitingPod)) {
	for _, w := range h.waiting {
		f(w)
	}
}

func gangPod(ns, gang string) *v1.Pod {
	p := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: ns}}
	if gang != "" {
		p.Labels = map[string]string{LabelGang: gang, LabelGangSize: "3"}
	}
	return p
}

// kube-scheduler times out one waiting pod at a time. The rest of its gang must
// go with it, and nobody else.
func TestATimeoutReleasesTheWholeGang(t *testing.T) {
	h := &fakeHandle{waiting: []*fakeWaiting{{pod: gangPod("a", "g")}, {pod: gangPod("a", "g")}, {pod: gangPod("a", "other")}, {pod: gangPod("b", "g")}, {pod: gangPod("a", "")}}}
	m := &MixSched{h: h}
	m.Unreserve(context.Background(), nil, gangPod("a", ""), "")
	for i, w := range h.waiting {
		if w.rejected {
			t.Fatalf("pod %d was rejected because a pod without a gang was", i)
		}
	}
	m.Unreserve(context.Background(), nil, gangPod("a", "g"), "")
	for i, want := range []bool{true, true, false, false, false} {
		if h.waiting[i].rejected != want {
			t.Errorf("waiting pod %d: rejected %v, want %v", i, h.waiting[i].rejected, want)
		}
	}
}
