package avtower

import (
	"math"
	"math/cmplx"
)

// stftMono is the complex Hann STFT the note uses: n_fft, hop, zero
// boundary of n_fft/2, end padding to a whole number of hops, spectrum
// scale 1/sum(window), one-sided.
func stftMono(x []float64, nfft, hop int) [][]complex128 {
	win := hannPeriodic(nfft)
	wsum := 0.0
	for _, v := range win {
		wsum += v
	}
	scale := 1 / wsum
	pad := nfft / 2
	ext := make([]float64, len(x)+2*pad)
	copy(ext[pad:], x)
	nadd := padEnd(len(ext), nfft, hop)
	buf := ext
	if nadd > 0 {
		buf = make([]float64, len(ext)+nadd)
		copy(buf, ext)
	}
	nseg := 1 + (len(buf)-nfft)/hop
	if nseg < 1 {
		nseg = 1
		buf = make([]float64, nfft)
		copy(buf, ext)
	}
	bins := nfft/2 + 1
	z := make([][]complex128, bins)
	for k := range z {
		z[k] = make([]complex128, nseg)
	}
	frame := make([]complex128, nfft)
	for s := 0; s < nseg; s++ {
		off := s * hop
		for i := 0; i < nfft; i++ {
			frame[i] = complex(buf[off+i]*win[i], 0)
		}
		fft(frame, false)
		for k := 0; k < bins; k++ {
			z[k][s] = frame[k] * complex(scale, 0)
		}
	}
	return z
}

// istftMono inverts stftMono and returns the first n samples.
func istftMono(z [][]complex128, nfft, hop, n int) []float64 {
	if len(z) == 0 || len(z[0]) == 0 {
		return make([]float64, n)
	}
	win := hannPeriodic(nfft)
	wsum := 0.0
	for _, v := range win {
		wsum += v
	}
	nseg := len(z[0])
	outLen := nfft + (nseg-1)*hop
	acc := make([]float64, outLen)
	norm := make([]float64, outLen)
	spec := make([]complex128, nfft)
	for s := 0; s < nseg; s++ {
		for i := range spec {
			spec[i] = 0
		}
		for k := 0; k < len(z) && k < nfft; k++ {
			spec[k] = z[k][s]
		}
		for k := 1; k < nfft/2; k++ {
			spec[nfft-k] = cmplx.Conj(spec[k])
		}
		fft(spec, true)
		off := s * hop
		for i := 0; i < nfft; i++ {
			acc[off+i] += real(spec[i]) * wsum * win[i]
			norm[off+i] += win[i] * win[i]
		}
	}
	pad := nfft / 2
	if 2*pad >= len(acc) {
		return make([]float64, n)
	}
	acc = acc[pad : len(acc)-pad]
	norm = norm[pad : len(norm)-pad]
	for i := range acc {
		if norm[i] > 1e-10 {
			acc[i] /= norm[i]
		}
	}
	if n >= 0 && n < len(acc) {
		acc = acc[:n]
	}
	return acc
}

func hannPeriodic(n int) []float64 {
	w := make([]float64, n)
	for i := range w {
		w[i] = 0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/float64(n))
	}
	return w
}

// padEnd is scipy's nadd: (-(length-nperseg) % hop) % nperseg.
func padEnd(length, nperseg, hop int) int {
	diff := length - nperseg
	neg := -diff % hop
	if neg < 0 {
		neg += hop
	}
	return neg % nperseg
}

func fft(a []complex128, invert bool) {
	n := len(a)
	for i, j := 1, 0; i < n; i++ {
		bit := n >> 1
		for ; j&bit != 0; bit >>= 1 {
			j ^= bit
		}
		j ^= bit
		if i < j {
			a[i], a[j] = a[j], a[i]
		}
	}
	for length := 2; length <= n; length <<= 1 {
		ang := 2 * math.Pi / float64(length)
		if invert {
			ang = -ang
		}
		wlen := cmplx.Rect(1, ang)
		half := length / 2
		for i := 0; i < n; i += length {
			w := complex(1, 0)
			for j := 0; j < half; j++ {
				u := a[i+j]
				v := a[i+j+half] * w
				a[i+j] = u + v
				a[i+j+half] = u - v
				w *= wlen
			}
		}
	}
	if invert {
		inv := 1 / float64(n)
		for i := range a {
			a[i] *= complex(inv, 0)
		}
	}
}
