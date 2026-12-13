package avtower

import (
	"fmt"
	"math"

	"hodgemix/hptn"
)

// Config is one modality's HPTN setting. L = M + K trits.
type Config struct {
	M int
	K int
	G float64
}

// VideoConfig is the note's video default: m=1, K=5, g=0.5, L=6.
func VideoConfig() Config { return Config{M: 1, K: 5, G: 0.5} }

// AudioConfig is the note's audio default: m=3, K=5, g=0.5, L=8.
func AudioConfig() Config { return Config{M: 3, K: 5, G: 0.5} }

func (c Config) L() int { return c.M + c.K }

func (c Config) bound() float64 { return math.Pow(3, float64(c.M)) * math.Pi }

// Batch is one modality after the tower. Codes are balanced trits, least
// significant first, NTok tokens of Dim components. Mu and S are the
// per-sample Hodge statistics the decoder adds back.
type Batch struct {
	Codes    hptn.Code
	NTok     int
	Dim      int
	Mu       []float64
	S        float64
	Phase    []float64 // arg z_n, NTok * Dim/2
	Measures []float64
	cfg      Config
	geom     geom
}

type geom struct {
	kind               string
	T, H, W, C         int
	nt, nh, nw         int
	pt, ph, pw         int
	F, nfft, hop       int
	nf, patchF, patchT int
	samples, sr        int
}

// TokenMean is the mean of each token's covered cells, one value per channel.
// Padded samples outside the real extent are left out, so a still frame's
// time pad does not pull a flat color toward black. A non-video batch
// returns feats unchanged.
func (b Batch) TokenMean(feats [][]float32) ([][]float32, error) {
	if b.geom.kind != "video" {
		return feats, nil
	}
	if len(feats) != b.NTok {
		return nil, fmt.Errorf("avtower: %d means, %d tokens", len(feats), b.NTok)
	}
	g := b.geom
	out := make([][]float32, b.NTok)
	for ti := 0; ti < g.nt; ti++ {
		ft := min(g.pt, g.T-ti*g.pt)
		for hi := 0; hi < g.nh; hi++ {
			fh := min(g.ph, g.H-hi*g.ph)
			for wi := 0; wi < g.nw; wi++ {
				fw := min(g.pw, g.W-wi*g.pw)
				tok := (ti*g.nh+hi)*g.nw + wi
				if len(feats[tok]) != b.Dim {
					return nil, fmt.Errorf("avtower: token %d width %d, want %d", tok, len(feats[tok]), b.Dim)
				}
				sum := make([]float64, g.C)
				e := 0
				for t := 0; t < g.pt; t++ {
					for r := 0; r < g.ph; r++ {
						for c := 0; c < g.pw; c++ {
							real := t < ft && r < fh && c < fw
							for ch := 0; ch < g.C; ch++ {
								if real {
									sum[ch] += float64(feats[tok][e])
								}
								e++
							}
						}
					}
				}
				m := make([]float32, g.C)
				n := ft * fh * fw
				if n > 0 {
					inv := 1 / float64(n)
					for ch := range m {
						m[ch] = float32(sum[ch] * inv)
					}
				}
				out[tok] = m
			}
		}
	}
	return out, nil
}

// Cochain decodes the codes and returns each token's feature in R^Dim,
// with μ and s restored, plus one phase per token (the first complex pair).
func (b Batch) Cochain() (feats [][]float32, phase []float64, err error) {
	u, err := b.decodeU()
	if err != nil {
		return nil, nil, err
	}
	feats = make([][]float32, b.NTok)
	phase = make([]float64, b.NTok)
	pairs := b.Dim / 2
	for i := 0; i < b.NTok; i++ {
		row := make([]float32, b.Dim)
		for j := 0; j < b.Dim; j++ {
			row[j] = float32(u[i*b.Dim+j])
		}
		feats[i] = row
		if len(b.Phase) >= (i+1)*pairs && pairs > 0 {
			phase[i] = b.Phase[i*pairs]
		}
	}
	return feats, phase, nil
}

// DecodeVideo rebuilds frames in [0, 1], shape T*H*W*C, row-major.
func (b Batch) DecodeVideo() ([]float32, error) {
	if b.geom.kind != "video" {
		return nil, fmt.Errorf("avtower: not a video batch")
	}
	u, err := b.decodeU()
	if err != nil {
		return nil, err
	}
	g := b.geom
	out := make([]float32, g.T*g.H*g.W*g.C)
	pt, ph, pw := g.pt, g.ph, g.pw
	for ti := 0; ti < g.nt; ti++ {
		for hi := 0; hi < g.nh; hi++ {
			for wi := 0; wi < g.nw; wi++ {
				tok := (ti*g.nh+hi)*g.nw + wi
				base := tok * b.Dim
				e := 0
				for t := 0; t < pt; t++ {
					for r := 0; r < ph; r++ {
						for c := 0; c < pw; c++ {
							tt, yy, xx := ti*pt+t, hi*ph+r, wi*pw+c
							for ch := 0; ch < g.C; ch++ {
								if tt < g.T && yy < g.H && xx < g.W {
									out[((tt*g.H+yy)*g.W+xx)*g.C+ch] = float32(u[base+e])
								}
								e++
							}
						}
					}
				}
			}
		}
	}
	return out, nil
}

// DecodeAudio rebuilds the mono wave.
func (b Batch) DecodeAudio() ([]float32, error) {
	if b.geom.kind != "audio" {
		return nil, fmt.Errorf("avtower: not an audio batch")
	}
	u, err := b.decodeU()
	if err != nil {
		return nil, err
	}
	g := b.geom
	bins, frames := g.F, g.T
	z := make([][]complex128, bins)
	for i := range z {
		z[i] = make([]complex128, frames)
	}
	pf, pt := g.patchF, g.patchT
	for fi := 0; fi < g.nf; fi++ {
		for ti := 0; ti < g.nt; ti++ {
			tok := fi*g.nt + ti
			base := tok * b.Dim
			e := 0
			for bf := 0; bf < pf; bf++ {
				for bt := 0; bt < pt; bt++ {
					f, t := fi*pf+bf, ti*pt+bt
					re := u[base+e]
					im := u[base+e+1]
					e += 2
					if f < bins && t < frames {
						z[f][t] = complex(re, im)
					}
				}
			}
		}
	}
	wave := istftMono(z, g.nfft, g.hop, g.samples)
	out := make([]float32, len(wave))
	for i, v := range wave {
		out[i] = float32(v)
	}
	return out, nil
}

func (b Batch) decodeU() ([]float64, error) {
	tw, err := Default()
	if err != nil {
		return nil, err
	}
	if b.Dim < 2 || b.Dim%2 != 0 || b.Codes.N != b.NTok*b.Dim || b.Codes.L != b.cfg.L() {
		return nil, fmt.Errorf("avtower: code shape %d×%d L=%d", b.NTok, b.Dim, b.Codes.L)
	}
	if len(b.Mu) != b.Dim || b.S <= 0 {
		return nil, fmt.Errorf("avtower: missing Hodge statistics")
	}
	n := b.Codes.Int()
	bound := b.cfg.bound()
	rb := tw.ReadoutBound()
	g := b.cfg.G
	u := make([]float64, len(n))
	pairs := b.Dim / 2
	for tok := 0; tok < b.NTok; tok++ {
		for p := 0; p < pairs; p++ {
			i0 := tok*b.Dim + 2*p
			yr := dequant(n[i0], b.cfg) / bound
			yi := dequant(n[i0+1], b.cfg) / bound
			seed, err := tw.Inverse(complex(yr, yi) * complex(rb, 0))
			if err != nil {
				return nil, err
			}
			w := seed * complex(bound*math.Sqrt2, 0)
			z0 := real(w) / (2 * math.Pi * g)
			z1 := imag(w) / (2 * math.Pi * g)
			u[i0] = b.S*z0 + b.Mu[2*p]
			u[i0+1] = b.S*z1 + b.Mu[2*p+1]
		}
	}
	return u, nil
}

// EncodeVideo packs frames, already in [0, 1], as tubelets of 2×8×8.
// frames is T*H*W*C, row-major, C channels.
func EncodeVideo(frames []float32, t, h, w, c int) (Batch, error) {
	return encodeVideo(frames, t, h, w, c, VideoConfig())
}

func encodeVideo(frames []float32, T, H, W, C int, cfg Config) (Batch, error) {
	if T < 1 || H < 1 || W < 1 || C < 1 || len(frames) != T*H*W*C {
		return Batch{}, fmt.Errorf("avtower: video shape %d×%d×%d×%d, got %d", T, H, W, C, len(frames))
	}
	const pt, ph, pw = 2, 8, 8
	if (pt*ph*pw*C)%2 != 0 {
		return Batch{}, fmt.Errorf("avtower: tubelet width must be even")
	}
	nt, nh, nw := ceilDiv(T, pt), ceilDiv(H, ph), ceilDiv(W, pw)
	dim := pt * ph * pw * C
	nTok := nt * nh * nw
	U := make([]float64, nTok*dim)
	meas := make([]float64, nTok)
	for ti := 0; ti < nt; ti++ {
		ft := min(pt, T-ti*pt)
		for hi := 0; hi < nh; hi++ {
			fh := min(ph, H-hi*ph)
			for wi := 0; wi < nw; wi++ {
				fw := min(pw, W-wi*pw)
				tok := (ti*nh+hi)*nw + wi
				meas[tok] = float64(ft * fh * fw)
				base := tok * dim
				e := 0
				for t := 0; t < pt; t++ {
					for r := 0; r < ph; r++ {
						for c := 0; c < pw; c++ {
							tt, yy, xx := ti*pt+t, hi*ph+r, wi*pw+c
							for ch := 0; ch < C; ch++ {
								if tt < T && yy < H && xx < W {
									U[base+e] = float64(frames[((tt*H+yy)*W+xx)*C+ch])
								}
								e++
							}
						}
					}
				}
			}
		}
	}
	b, err := encodeFeatures(U, meas, nTok, dim, cfg)
	if err != nil {
		return Batch{}, err
	}
	b.geom = geom{kind: "video", T: T, H: H, W: W, C: C, nt: nt, nh: nh, nw: nw, pt: pt, ph: ph, pw: pw}
	return b, nil
}

// EncodeAudio packs a mono wave at sr into 8-bin by 4-frame STFT tokens.
func EncodeAudio(wave []float32, sr int) (Batch, error) {
	return encodeAudio(wave, sr, AudioConfig())
}

func encodeAudio(wave []float32, sr int, cfg Config) (Batch, error) {
	if sr < 1 || len(wave) == 0 {
		return Batch{}, fmt.Errorf("avtower: audio sr %d samples %d", sr, len(wave))
	}
	const nfft, hop, pf, pt = 512, 256, 8, 4
	x := make([]float64, len(wave))
	for i, v := range wave {
		x[i] = float64(v)
	}
	z := stftMono(x, nfft, hop)
	bins, frames := len(z), len(z[0])
	nf, nt := ceilDiv(bins, pf), ceilDiv(frames, pt)
	dim := 2 * pf * pt
	nTok := nf * nt
	U := make([]float64, nTok*dim)
	for fi := 0; fi < nf; fi++ {
		for ti := 0; ti < nt; ti++ {
			tok := fi*nt + ti
			base := tok * dim
			e := 0
			for bf := 0; bf < pf; bf++ {
				for bt := 0; bt < pt; bt++ {
					f, t := fi*pf+bf, ti*pt+bt
					var v complex128
					if f < bins && t < frames {
						v = z[f][t]
					}
					U[base+e] = real(v)
					U[base+e+1] = imag(v)
					e += 2
				}
			}
		}
	}
	df := float64(sr) / float64(nfft)
	ny := float64(sr) / 2
	band := make([]float64, nf)
	for fi := 0; fi < nf; fi++ {
		var ext float64
		for bf := 0; bf < pf; bf++ {
			k := fi*pf + bf
			if k >= bins {
				continue
			}
			lo := clip((float64(k)-0.5)*df, 0, ny)
			hi := clip((float64(k)+0.5)*df, 0, ny)
			ext += hzToMel(hi) - hzToMel(lo)
		}
		band[fi] = ext
	}
	meas := make([]float64, nTok)
	for fi := 0; fi < nf; fi++ {
		for ti := 0; ti < nt; ti++ {
			nfr := min(pt, frames-ti*pt)
			dur := float64(nfr*hop) / float64(sr)
			meas[fi*nt+ti] = band[fi] * dur
		}
	}
	b, err := encodeFeatures(U, meas, nTok, dim, cfg)
	if err != nil {
		return Batch{}, err
	}
	b.geom = geom{
		kind: "audio", F: bins, T: frames, nfft: nfft, hop: hop,
		nf: nf, nt: nt, patchF: pf, patchT: pt, samples: len(wave), sr: sr,
	}
	return b, nil
}

func encodeFeatures(U, meas []float64, nTok, dim int, cfg Config) (Batch, error) {
	if dim%2 != 0 {
		return Batch{}, fmt.Errorf("avtower: feature width %d is odd", dim)
	}
	tw, err := Default()
	if err != nil {
		return Batch{}, err
	}
	mu, s, err := hodgeStats(U, meas, nTok, dim)
	if err != nil {
		return Batch{}, err
	}
	bound := cfg.bound()
	rb := tw.ReadoutBound()
	n := make([]int64, nTok*dim)
	phase := make([]float64, nTok*(dim/2))
	pairs := dim / 2
	for tok := 0; tok < nTok; tok++ {
		for p := 0; p < pairs; p++ {
			i0 := tok*dim + 2*p
			z0 := (U[i0] - mu[2*p]) / s
			z1 := (U[i0+1] - mu[2*p+1]) / s
			x0, _ := poleClamp(z0, cfg)
			x1, _ := poleClamp(z1, cfg)
			seed := complex(x0, x1) / complex(bound*math.Sqrt2, 0)
			R, ph, _, err := tw.Forward(seed)
			if err != nil {
				return Batch{}, err
			}
			phase[tok*pairs+p] = ph
			y := R / complex(rb, 0)
			n[i0] = quantize(real(y)*bound, cfg)
			n[i0+1] = quantize(imag(y)*bound, cfg)
		}
	}
	code, err := hptn.IntToBT(n, cfg.L())
	if err != nil {
		return Batch{}, err
	}
	return Batch{
		Codes: code, NTok: nTok, Dim: dim, Mu: mu, S: s,
		Phase: phase, Measures: meas, cfg: cfg,
	}, nil
}

func hodgeStats(U, meas []float64, nTok, dim int) (mu []float64, s float64, err error) {
	var sum float64
	for _, m := range meas {
		if m < 0 {
			return nil, 0, fmt.Errorf("avtower: negative cell measure")
		}
		sum += m
	}
	if sum <= 0 || len(meas) != nTok || len(U) != nTok*dim {
		return nil, 0, fmt.Errorf("avtower: measures do not partition the sample")
	}
	mu = make([]float64, dim)
	for i := 0; i < nTok; i++ {
		w := meas[i] / sum
		for j := 0; j < dim; j++ {
			mu[j] += w * U[i*dim+j]
		}
	}
	var acc float64
	for i := 0; i < nTok; i++ {
		w := meas[i] / sum
		var cell float64
		for j := 0; j < dim; j++ {
			d := U[i*dim+j] - mu[j]
			cell += d * d
		}
		acc += w * cell / float64(dim)
	}
	return mu, math.Sqrt(acc + eps), nil
}

func poleClamp(z float64, cfg Config) (float64, bool) {
	r := 2 * math.Pi * cfg.G * z
	b := cfg.bound()
	x := r
	if x > b {
		x = b
	} else if x < -b {
		x = -b
	}
	return x, r >= b || r <= -b
}

func quantize(x float64, cfg Config) int64 {
	n := hptn.RintEven(math.Pow(3, float64(cfg.K)) * x / (2 * math.Pi))
	lim := (pow3(cfg.L()) - 1) / 2
	if n > lim {
		return lim
	}
	if n < -lim {
		return -lim
	}
	return n
}

func dequant(n int64, cfg Config) float64 {
	return 2 * math.Pi * float64(n) / math.Pow(3, float64(cfg.K))
}

func pow3(n int) int64 {
	p := int64(1)
	for i := 0; i < n; i++ {
		p *= 3
	}
	return p
}

func hzToMel(f float64) float64 { return 2595 * math.Log10(1+f/700) }

func clip(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func ceilDiv(a, b int) int { return (a + b - 1) / b }
