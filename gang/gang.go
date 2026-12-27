// Package gang holds the decisions of the scheduler plugin's gang scheduling
// (k8s/scheduler/plugin). It knows nothing about Kubernetes, so it is tested
// without a cluster or a Kubernetes checkout.
package gang

// Slots is how many pods of per GPUs fit on nodes with these free GPUs. Free
// GPUs on different nodes do not add up: four nodes with 2 free GPUs hold no
// 8-GPU pod.
func Slots(free []int64, per int64) int {
	n := 0
	for _, f := range free {
		if per > 0 && f >= per {
			n += int(f / per)
		}
	}
	return n
}

// Step is what to do when a member of a gang comes up for scheduling.
type Step int

const (
	// GiveUp: the missing members do not fit now. The gang must let go of the
	// GPUs its waiting members hold, or two half-placed gangs block each other.
	GiveUp Step = iota
	// Hold: place this member and let it wait for the others.
	Hold
	// Go: this member completes the gang, all may bind.
	Go
)

// Next decides for one member. placed counts members that are bound or
// waiting, without this one.
func Next(size, placed int, free []int64, per int64) Step {
	missing := size - placed
	switch {
	case per > 0 && Slots(free, per) < missing:
		return GiveUp
	case missing <= 1:
		return Go
	}
	return Hold
}
