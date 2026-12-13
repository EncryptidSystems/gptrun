// Replay recorded best-first decoding queue traces (insert key >= 0, extract = -1)
// against three queues and report ns per operation.
package main

import (
	"fmt"
	"os"
	"sort"

	"gptrun/internal/mrhq"
)

func main() {
	tr, C := mrhq.Load(os.Args[1])
	reps := 15
	rad := mrhq.PaperRadices()
	type cfg struct {
		name string
		mk   func() mrhq.Queue
	}
	cfgs := []cfg{
		{"binary heap (hand-written)", func() mrhq.Queue { return &mrhq.BHeap{} }},
		{"container/heap", func() mrhq.Queue { return &mrhq.CHeap{} }},
		{"MRH binary (2)^11", func() mrhq.Queue { return mrhq.NewMRH(rad[0], C) }},
		{"MRH mixed (2,4,8,32)", func() mrhq.Queue { return mrhq.NewMRH(rad[1], C) }},
		{"MRH (16,16,8)", func() mrhq.Queue { return mrhq.NewMRH(rad[2], C) }},
		{"MRH (64,32)", func() mrhq.Queue { return mrhq.NewMRH(rad[3], C) }},
	}
	var ref int64
	for ci, c := range cfgs {
		var ts []float64
		var ops int
		var chk int64
		for r := 0; r < reps; r++ {
			d, o, ck := mrhq.Run(tr, c.mk)
			ts = append(ts, float64(d.Nanoseconds()))
			ops, chk = o, ck
		}
		if ci == 0 {
			ref = chk
		}
		sort.Float64s(ts)
		fmt.Printf("%s\n", mrhq.FormatReport(c.name, ops,
			ts[len(ts)/2]/float64(ops), ts[0]/float64(ops), ts[len(ts)-1]/float64(ops), chk == ref))
	}
}
