// Package avtower is the A/V tower from the November 2026 design note.
// The Python tree in avtower.zip is the proof of that note. This package
// is the same pipeline: Whitney L2 centering, the pole clamp, the L-A
// tower at bias iπ/2, the Koenigs readout, and balanced-ternary codes.
package avtower

import (
	"fmt"
	"math"
	"math/cmplx"
	"sync"

	"hodgemix/tower"
)

const (
	depth  = 8
	radius = 0.30
	// eps is the Whitney scale floor in HPTN.
	eps = 1e-12
)

// cLA and sLA are the L-A constants, TD Def. 14.1.
var (
	cLA = cmplx.Exp(complex(0, math.Pi*math.E))
	sLA = complex(-math.Sin(1), 0)
)

// Tower is the weight-tied L-A tower on the disc B(z*, radius).
type Tower struct {
	Sigma  complex128
	Z      complex128
	Lambda complex128
	Radius float64
	Depth  int
	Bound  float64 // max |phi_n|/r on the boundary circle
	DiscOK bool
}

var (
	defOnce sync.Once
	defT    *Tower
	defErr  error
)

// Default is the note's tower: bias iπ/2, radius 0.30, depth 8.
func Default() (*Tower, error) {
	defOnce.Do(func() {
		defT, defErr = New(complex(0, math.Pi/2), complex(1.24614831, 0.08792259), radius, depth)
	})
	return defT, defErr
}

// New refines z0 to the fixed point of T at this bias and checks the disc.
func New(sigma, z0 complex128, r float64, n int) (*Tower, error) {
	z := z0
	var lam complex128
	for i := 0; i < 100; i++ {
		tv, tp, err := laEval(z, sigma)
		if err != nil {
			return nil, err
		}
		step := (tv - z) / (tp - 1)
		z -= step
		lam = tp
		if cmplx.Abs(step) < 1e-15 {
			break
		}
	}
	t := &Tower{Sigma: sigma, Z: z, Lambda: lam, Radius: r, Depth: n}
	if err := t.certify(); err != nil {
		return nil, err
	}
	return t, nil
}

func laEval(z, sigma complex128) (complex128, complex128, error) {
	w, ok := tower.LambertW0(z)
	if !ok || w == 0 {
		return 0, 0, fmt.Errorf("avtower: Lambert W failed at %v", z)
	}
	u := cLA / w
	a := cmplx.Sin(u) * cmplx.Sin(z)
	s := sLA*cmplx.Sin(z) + sigma
	if a == 0 || s == 0 {
		return 0, 0, fmt.Errorf("avtower: L-A singular at %v", z)
	}
	n := cmplx.Log(a)
	d := cmplx.Log(s)
	if d == 0 {
		return 0, 0, fmt.Errorf("avtower: log denominator is 0 at %v", z)
	}
	wp := w / (z * (1 + w))
	up := -cLA * wp / (w * w)
	ap := cmplx.Cos(u)*up*cmplx.Sin(z) + cmplx.Sin(u)*cmplx.Cos(z)
	np := ap / a
	dp := sLA * cmplx.Cos(z) / s
	tv := n / d
	tp := (np*d - n*dp) / (d * d)
	return tv, tp, nil
}

// certify samples the boundary and the interior the way the note does.
func (t *Tower) certify() error {
	const nb = 8192
	const ni = 161
	r, z0 := t.Radius, t.Z
	var maxTp, maxNW float64
	var maxPhi float64
	for i := 0; i < nb; i++ {
		th := 2 * math.Pi * float64(i) / nb
		z := z0 + complex(r*math.Cos(th), r*math.Sin(th))
		_, tp, err := laEval(z, t.Sigma)
		if err != nil {
			return err
		}
		a := cmplx.Abs(tp)
		if a > maxTp {
			maxTp = a
		}
		nw := cmplx.Abs(tp/t.Lambda - 1)
		if nw > maxNW {
			maxNW = nw
		}
		phi, _, _, _, err := t.phiN(z)
		if err != nil {
			return err
		}
		if p := cmplx.Abs(phi); p > maxPhi {
			maxPhi = p
		}
	}
	minA, minS, minD, minZ := math.Inf(1), math.Inf(1), math.Inf(1), math.Inf(1)
	check := func(z complex128) error {
		w, ok := tower.LambertW0(z)
		if !ok || w == 0 {
			return fmt.Errorf("avtower: Lambert W failed at %v", z)
		}
		u := cLA / w
		a := cmplx.Sin(u) * cmplx.Sin(z)
		s := sLA*cmplx.Sin(z) + t.Sigma
		d := cmplx.Log(s)
		if v := math.Pi - math.Abs(cmplx.Phase(a)); v < minA {
			minA = v
		}
		if v := math.Pi - math.Abs(cmplx.Phase(s)); v < minS {
			minS = v
		}
		if v := cmplx.Abs(d); v < minD {
			minD = v
		}
		if v := cmplx.Abs(z); v < minZ {
			minZ = v
		}
		return nil
	}
	for i := 0; i < nb; i++ {
		th := 2 * math.Pi * float64(i) / nb
		if err := check(z0 + complex(r*math.Cos(th), r*math.Sin(th))); err != nil {
			return err
		}
	}
	for iy := 0; iy < ni; iy++ {
		y := -r + 2*r*float64(iy)/float64(ni-1)
		for ix := 0; ix < ni; ix++ {
			x := -r + 2*r*float64(ix)/float64(ni-1)
			if x*x+y*y > r*r {
				continue
			}
			if err := check(z0 + complex(x, y)); err != nil {
				return err
			}
		}
	}
	t.Bound = maxPhi / r
	t.DiscOK = maxTp < 1 && maxNW < 1 && minA > 0 && minS > 0 && minD > 0 && minZ > 0
	if !t.DiscOK {
		return fmt.Errorf("avtower: disc failed |T'|=%g |T'/λ-1|=%g", maxTp, maxNW)
	}
	return nil
}

func (t *Tower) phiN(z0 complex128) (phi, dphi, zn complex128, kappa float64, err error) {
	z := z0
	dz := complex(1, 0)
	for k := 0; k < t.Depth; k++ {
		tv, tp, e := laEval(z, t.Sigma)
		if e != nil {
			return 0, 0, 0, 0, e
		}
		dz *= tp
		z = tv
	}
	scale := cmplx.Pow(t.Lambda, complex(float64(-t.Depth), 0))
	phi = scale * (z - t.Z)
	dphi = scale * dz
	kappa = cmplx.Abs(dz) / cmplx.Abs(z)
	return phi, dphi, z, kappa, nil
}

// Forward seeds z* + r u and returns the Koenigs readout phi_n/r, arg z_n, and kappa.
func (t *Tower) Forward(u complex128) (readout complex128, phase, kappa float64, err error) {
	if cmplx.Abs(u) > 1+1e-12 {
		return 0, 0, 0, fmt.Errorf("avtower: seed %v is outside the unit disc", u)
	}
	z0 := t.Z + complex(t.Radius, 0)*u
	phi, _, zn, kap, err := t.phiN(z0)
	if err != nil {
		return 0, 0, 0, err
	}
	return phi / complex(t.Radius, 0), cmplx.Phase(zn), kap, nil
}

// Inverse solves phi_n(z0) = r * readout and returns u.
func (t *Tower) Inverse(readout complex128) (complex128, error) {
	r := complex(t.Radius, 0)
	target := r * readout
	z := t.project(t.Z + target)
	for i := 0; i < 60; i++ {
		phi, dphi, _, _, err := t.phiN(z)
		if err != nil {
			return 0, err
		}
		if dphi == 0 {
			break
		}
		step := (phi - target) / dphi
		next := t.project(z - step)
		if cmplx.Abs(next-z) < 1e-11 {
			z = next
			break
		}
		z = next
	}
	return (z - t.Z) / r, nil
}

func (t *Tower) project(z complex128) complex128 {
	d := z - t.Z
	m := cmplx.Abs(d)
	if m > t.Radius && m > 0 {
		d *= complex(t.Radius/m, 0)
	}
	return t.Z + d
}

// ReadoutBound is B with the note's 1e-9 guard, so |y| = |R|/B stays ≤ 1.
func (t *Tower) ReadoutBound() float64 { return t.Bound * (1 + 1e-9) }
