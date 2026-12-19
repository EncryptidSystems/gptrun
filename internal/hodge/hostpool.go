package hodge

import (
	"os"
	"runtime"
	"strconv"
	"sync"
	"sync/atomic"
	"time"
)

// hostPool runs one parallel region at a time on persistent workers. A token
// is a few hundred short regions, so a worker spins for a while after each one
// before it parks: waking a parked thread costs more than most regions take.
//
// A region is cut into a few chunks per worker and the chunks are claimed as
// workers come free, so a worker the OS preempts holds back only the chunk it
// holds, not a fixed share. Each region is its own object: a worker that
// arrives after a region finished finds no chunk left in it and cannot touch
// the next one.
type hostPool struct {
	n        int // workers, the caller included
	cur      atomic.Pointer[region]
	wake     []chan struct{}
	sleeping []atomic.Bool
	mu       sync.Mutex // one region at a time
}

type region struct {
	f     func(w, lo, hi int)
	n     int
	align int
	parts int64 // workers, for the chunk size
	next  atomic.Int64
	done  atomic.Int64 // units finished
}

const poolSpin = 2 * time.Millisecond

var (
	poolOnce sync.Once
	pool     *hostPool
)

// workPool is shared by every model. MODELRUN_THREADS sets its size; the
// default is the physical cores: the kernels are bound by memory, and a
// second thread per core only adds stragglers.
func workPool() *hostPool {
	poolOnce.Do(func() {
		n := defaultThreads()
		if s, err := strconv.Atoi(os.Getenv("MODELRUN_THREADS")); err == nil && s > 0 {
			n = s
		}
		pool = newPool(n)
	})
	return pool
}

func defaultThreads() int {
	n := runtime.GOMAXPROCS(0)
	if c := physicalCores(); c > 0 && c < n {
		n = c
	}
	return max(n, 1)
}

func newPool(n int) *hostPool {
	if n < 1 {
		n = 1
	}
	p := &hostPool{n: n}
	p.wake = make([]chan struct{}, n)
	p.sleeping = make([]atomic.Bool, n)
	for w := 1; w < n; w++ {
		p.wake[w] = make(chan struct{}, 1)
		go p.worker(w)
	}
	return p
}

func (p *hostPool) worker(w int) {
	var last *region
	for {
		start := time.Now()
		r := p.cur.Load()
		for i := 0; r == last; i++ {
			cpuPause()
			if i&255 == 255 && time.Since(start) >= poolSpin {
				p.sleeping[w].Store(true)
				if p.cur.Load() == last {
					<-p.wake[w]
				}
				p.sleeping[w].Store(false)
				start = time.Now()
			}
			r = p.cur.Load()
		}
		last = r
		r.run(w)
	}
}

// run claims chunks until none is left. A chunk is a share of what remains
// (guided scheduling): large while the region is full, down to one aligned
// unit at the end, so the workers finish together.
func (r *region) run(w int) {
	n := int64(r.n)
	al := int64(r.align)
	for {
		lo := r.next.Load()
		if lo >= n {
			return
		}
		size := (n - lo) / (2 * r.parts)
		size = max(al, (size+al-1)/al*al)
		hi := min(lo+size, n)
		if !r.next.CompareAndSwap(lo, hi) {
			continue
		}
		r.f(w, int(lo), int(hi))
		r.done.Add(hi - lo)
	}
}

// forRange runs f(w, lo, hi) over [0, n) in chunks whose bounds are multiples
// of align (the last may end short at n). w is the worker running the chunk, in
// [0, p.n): a worker runs one chunk at a time, so w can index scratch.
func (p *hostPool) forRange(n, align int, f func(w, lo, hi int)) {
	if n <= 0 {
		return
	}
	align = max(align, 1)
	if p.n == 1 || n <= align {
		f(0, 0, n)
		return
	}
	r := &region{f: f, n: n, align: align, parts: int64(p.n)}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.cur.Store(r)
	for w := 1; w < p.n; w++ {
		if p.sleeping[w].Load() {
			select {
			case p.wake[w] <- struct{}{}:
			default:
			}
		}
	}
	r.run(0)
	for i := 0; r.done.Load() != int64(n); i++ {
		if i&255 == 255 {
			runtime.Gosched()
		}
	}
}
