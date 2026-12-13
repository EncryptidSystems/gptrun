package avtower

import (
	"math"
	"math/cmplx"
	"testing"
)

func TestFixedPointMatchesNote(t *testing.T) {
	tw, err := Default()
	if err != nil {
		t.Fatal(err)
	}
	want := complex(1.24614831, 0.08792259)
	if cmplx.Abs(tw.Z-want) > 1e-5 {
		t.Fatalf("z* %v, note start %v", tw.Z, want)
	}
	if math.Abs(cmplx.Abs(tw.Lambda)-0.325076) > 5e-4 {
		t.Fatalf("|λ| %g, note 0.325076", cmplx.Abs(tw.Lambda))
	}
	if tw.Bound < 1.18 || tw.Bound > 1.21 {
		t.Fatalf("readout bound %g, note 1.1924", tw.Bound)
	}
	u := complex(0.2, -0.1)
	R, _, _, err := tw.Forward(u)
	if err != nil {
		t.Fatal(err)
	}
	back, err := tw.Inverse(R)
	if err != nil {
		t.Fatal(err)
	}
	if cmplx.Abs(back-u) > 1e-6 {
		t.Fatalf("inverse %v, seed %v", back, u)
	}
}

func TestFlatColorRoundTrip(t *testing.T) {
	const h, w = 8, 8
	red := fill(h, w, 1, 0, 0)
	green := fill(h, w, 0, 1, 0)
	rb, err := EncodeVideo(red, 1, h, w, 3)
	if err != nil {
		t.Fatal(err)
	}
	gb, err := EncodeVideo(green, 1, h, w, 3)
	if err != nil {
		t.Fatal(err)
	}
	if rb.NTok != 1 || rb.Dim != 384 || rb.Codes.L != 6 {
		t.Fatalf("red batch %d×%d L=%d", rb.NTok, rb.Dim, rb.Codes.L)
	}
	for _, d := range rb.Codes.D {
		if d != 0 {
			t.Fatal("a flat field's trits are not the zero code")
		}
	}
	rf, _, err := rb.Cochain()
	if err != nil {
		t.Fatal(err)
	}
	gf, _, err := gb.Cochain()
	if err != nil {
		t.Fatal(err)
	}
	if cosine(rf[0], gf[0]) > 0.2 {
		t.Fatalf("red/green cochain cosine %g", cosine(rf[0], gf[0]))
	}
	rm, err := rb.TokenMean(rf)
	if err != nil {
		t.Fatal(err)
	}
	gm, err := gb.TokenMean(gf)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(rm[0][0]-1)) > 1e-4 || math.Abs(float64(rm[0][1])) > 1e-4 || math.Abs(float64(rm[0][2])) > 1e-4 {
		t.Fatalf("red mean %v", rm[0])
	}
	if math.Abs(float64(gm[0][1]-1)) > 1e-4 || math.Abs(float64(gm[0][0])) > 1e-4 || math.Abs(float64(gm[0][2])) > 1e-4 {
		t.Fatalf("green mean %v", gm[0])
	}
	got, err := rb.DecodeVideo()
	if err != nil {
		t.Fatal(err)
	}
	if maxAbs(got, red) > 1e-5 {
		t.Fatalf("flat red decode error %g", maxAbs(got, red))
	}
}

func TestVideoBoundaryMeasure(t *testing.T) {
	const T, H, W = 5, 36, 44
	pix := make([]float32, T*H*W*3)
	b, err := EncodeVideo(pix, T, H, W, 3)
	if err != nil {
		t.Fatal(err)
	}
	var sum float64
	for _, m := range b.Measures {
		sum += m
	}
	if math.Abs(sum-float64(T*H*W)) > 1e-6 {
		t.Fatalf("measures %g, volume %d", sum, T*H*W)
	}
}

func TestSTFTRoundTrip(t *testing.T) {
	const sr = 16000
	n := sr / 10
	x := make([]float64, n)
	for i := range x {
		x[i] = 0.5 * math.Sin(2*math.Pi*440*float64(i)/sr)
	}
	z := stftMono(x, 512, 256)
	y := istftMono(z, 512, 256, n)
	var sig, err float64
	for i := range x {
		d := x[i] - y[i]
		sig += x[i] * x[i]
		err += d * d
	}
	snr := 10 * math.Log10(sig/err)
	if snr < 40 {
		t.Fatalf("stft round trip snr %g dB", snr)
	}
}

// TestAVTokenCensus records which tower tokens carry the sample.
// Flat video trits are the zero code. A tone's default audio trits are not.
func TestAVTokenCensus(t *testing.T) {
	const h, w = 8, 8
	red, err := EncodeVideo(fill(h, w, 1, 0, 0), 1, h, w, 3)
	if err != nil {
		t.Fatal(err)
	}
	green, err := EncodeVideo(fill(h, w, 0, 1, 0), 1, h, w, 3)
	if err != nil {
		t.Fatal(err)
	}
	if red.Codes.L != 6 || red.Dim != 384 || red.NTok != 1 {
		t.Fatalf("video token %d×%d L=%d", red.NTok, red.Dim, red.Codes.L)
	}
	if nnz(red.Codes.D) != 0 || nnz(green.Codes.D) != 0 {
		t.Fatal("flat color trits are not the zero code")
	}
	rf, _, err := red.Cochain()
	if err != nil {
		t.Fatal(err)
	}
	gf, _, err := green.Cochain()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("flat video trit tokens are identical zeros; cochain cosine %g", cosine(rf[0], gf[0]))
	rm, err := red.TokenMean(rf)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("flat red token mean %v", rm[0][:3])

	const sr = 16000
	n := sr / 5
	a440 := tone(n, sr, 440)
	a880 := tone(n, sr, 880)
	b440, err := EncodeAudio(a440, sr)
	if err != nil {
		t.Fatal(err)
	}
	b880, err := EncodeAudio(a880, sr)
	if err != nil {
		t.Fatal(err)
	}
	if b440.Codes.L != 8 || b440.Dim != 64 {
		t.Fatalf("audio token %d×%d L=%d", b440.NTok, b440.Dim, b440.Codes.L)
	}
	same := len(b440.Codes.D) == len(b880.Codes.D)
	if same {
		for i := range b440.Codes.D {
			if b440.Codes.D[i] != b880.Codes.D[i] {
				same = false
				break
			}
		}
	}
	c440, _, err := b440.Cochain()
	if err != nil {
		t.Fatal(err)
	}
	c880, _, err := b880.Cochain()
	if err != nil {
		t.Fatal(err)
	}
	minC, sumC := 1.0, 0.0
	ntok := b440.NTok
	if b880.NTok < ntok {
		ntok = b880.NTok
	}
	for i := 0; i < ntok; i++ {
		c := cosine(c440[i], c880[i])
		sumC += c
		if c < minC {
			minC = c
		}
	}
	t.Logf("audio L=%d tokens %d dim %d  440 nnz %d  880 nnz %d  codes equal %v  cochain mean cosine %g min %g",
		b440.Codes.L, b440.NTok, b440.Dim, nnz(b440.Codes.D), nnz(b880.Codes.D), same, sumC/float64(ntok), minC)
	if same {
		t.Fatal("440 Hz and 880 Hz audio trit tokens are the same")
	}
}

func nnz(d []int8) int {
	n := 0
	for _, v := range d {
		if v != 0 {
			n++
		}
	}
	return n
}

func tone(n, sr int, hz float64) []float32 {
	wave := make([]float32, n)
	for i := range wave {
		wave[i] = float32(0.4 * math.Sin(2*math.Pi*hz*float64(i)/float64(sr)))
	}
	return wave
}

func TestAudioToneRoundTrip(t *testing.T) {
	const sr = 16000
	n := sr / 5
	wave := make([]float32, n)
	for i := range wave {
		wave[i] = float32(0.4 * math.Sin(2*math.Pi*440*float64(i)/sr))
	}
	b, err := encodeAudio(wave, sr, Config{M: 3, K: 10, G: 0.5})
	if err != nil {
		t.Fatal(err)
	}
	if b.Dim != 64 || b.Codes.L != 13 {
		t.Fatalf("audio %d×%d L=%d tokens %d", b.NTok, b.Dim, b.Codes.L, b.NTok)
	}
	got, err := b.DecodeAudio()
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != n {
		t.Fatalf("decoded %d samples, want %d", len(got), n)
	}
	var sig, errv float64
	// The Hann boundary settles after one hop.
	for i := 512; i < n-512; i++ {
		d := float64(wave[i] - got[i])
		sig += float64(wave[i]) * float64(wave[i])
		errv += d * d
	}
	snr := 10 * math.Log10(sig/errv)
	if snr < 20 {
		t.Fatalf("audio codec snr %g dB", snr)
	}
}

func fill(h, w int, r, g, b float32) []float32 {
	o := make([]float32, h*w*3)
	for i := 0; i < h*w; i++ {
		o[3*i], o[3*i+1], o[3*i+2] = r, g, b
	}
	return o
}

func cosine(a, b []float32) float64 {
	var d, na, nb float64
	for i := range a {
		d += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	return d / math.Sqrt(na*nb)
}

func maxAbs(a, b []float32) float64 {
	var m float64
	for i := range a {
		d := math.Abs(float64(a[i] - b[i]))
		if d > m {
			m = d
		}
	}
	return m
}
