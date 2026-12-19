package hodge

import (
	"math"
	"unsafe"
)

// Host kernels. Each one has a pure-Go loop that defines its arithmetic, and
// on amd64 with AVX2 an assembly version that gives the same bits:
//
//   - ternRows: integer sums, exact in any order.
//   - i8Rows: integer sums, exact in any order.
//   - bf16Rows8: eight rows at once, each lane the scalar column-order loop.
//   - axpy, colDot: one lane per output element, each the scalar loop.
//
// Products are rounded to float32 before they are added (an explicit
// conversion, so the compiler never fuses them), as the assembly does.

// ternRows: out[4r+j] = sum over c < k of q[c] * ((w[r*k+c] >> 2j) & 3).
func ternRows(w []byte, q []int8, k, rows int, out []int32) {
	if rows <= 0 {
		return
	}
	_ = w[rows*k-1]
	_ = out[4*rows-1]
	k32 := 0
	if useAVX2 && k >= 32 {
		k32 = k &^ 31
		ternRowsAVX2(&w[0], &q[0], k32, k, rows, &out[0])
	} else {
		clear(out[:4*rows])
	}
	ternTail(w, q, k, k32, rows, out)
}

// tern2Rows is ternRows for two tokens, q0 into out0 and q1 into out1: one
// pass over the weights.
func tern2Rows(w []byte, q0, q1 []int8, k, rows int, out0, out1 []int32) {
	if !useAVX2 || k < 32 {
		ternRows(w, q0, k, rows, out0)
		ternRows(w, q1, k, rows, out1)
		return
	}
	if rows <= 0 {
		return
	}
	_ = w[rows*k-1]
	_ = q0[k-1]
	_ = q1[k-1]
	_ = out0[4*rows-1]
	_ = out1[4*rows-1]
	k32 := k &^ 31
	tern2RowsAVX2(&w[0], &q0[0], &q1[0], k32, k, rows, &out0[0], &out1[0])
	ternTail(w, q0, k, k32, rows, out0)
	ternTail(w, q1, k, k32, rows, out1)
}

// ternTail adds columns [k32, k) into out.
func ternTail(w []byte, q []int8, k, k32, rows int, out []int32) {
	if k32 == k {
		return
	}
	for r := 0; r < rows; r++ {
		var a0, a1, a2, a3 int32
		row := w[r*k : r*k+k]
		for c := k32; c < k; c++ {
			code := int32(row[c])
			x := int32(q[c])
			a0 += x * (code & 3)
			a1 += x * ((code >> 2) & 3)
			a2 += x * ((code >> 4) & 3)
			a3 += x * ((code >> 6) & 3)
		}
		o := out[4*r : 4*r+4]
		o[0] += a0
		o[1] += a1
		o[2] += a2
		o[3] += a3
	}
}

// i8Rows: out[r] = sum over c < k of w[r*k+c] * y[c]. |y| <= 16383.
func i8Rows(w []int8, y []int16, k, rows int, out []int32) {
	if rows <= 0 {
		return
	}
	_ = w[rows*k-1]
	_ = out[rows-1]
	k32 := 0
	if useAVX2 && k >= 32 {
		k32 = k &^ 31
		i8RowsAVX2(&w[0], &y[0], k32, k, rows, &out[0])
	} else {
		for i := range out[:rows] {
			out[i] = 0
		}
	}
	if k32 == k {
		return
	}
	for r := 0; r < rows; r++ {
		row := w[r*k : r*k+k]
		var a int32
		for c := k32; c < k; c++ {
			a += int32(row[c]) * int32(y[c])
		}
		out[r] += a
	}
}

// Six-bit rows: dp codes in [0, 63] a row (dp a multiple of 64), split into
// a nibble plane of dp/2 bytes a row and a 2-bit plane of dp/4. In each block
// of 64 columns, nibble byte i holds column i (low) and i+32 (high), and 2-bit
// byte i holds columns i, i+16, i+32, i+48: the layout u6RowsAVX2 unpacks
// sixteen columns at a time from.

// u6Pack writes one row's codes into its planes.
func u6Pack(u []uint8, lo, hi []byte) {
	for b := 0; b*64 < len(u); b++ {
		c := u[b*64 : b*64+64]
		l := lo[b*32 : b*32+32]
		h := hi[b*16 : b*16+16]
		for i := 0; i < 32; i++ {
			l[i] = c[i]&15 | (c[i+32]&15)<<4
		}
		for i := 0; i < 16; i++ {
			h[i] = c[i]>>4 | (c[i+16]>>4)<<2 | (c[i+32]>>4)<<4 | (c[i+48]>>4)<<6
		}
	}
}

// u6At is the code of column c of a row packed by u6Pack.
func u6At(lo, hi []byte, c int) int32 {
	b, i := c/64, c%64
	l := lo[b*32+i%32]
	if i >= 32 {
		l >>= 4
	}
	h := hi[b*16+i%16] >> (2 * (i / 16)) & 3
	return int32(l&15) | int32(h)<<4
}

// u6Rows: out[r] = sum over c < dp of code(r, c) * y[c], rows packed by u6Pack.
func u6Rows(lo, hi []byte, y []int16, dp, rows int, out []int32) {
	if rows <= 0 {
		return
	}
	_ = lo[rows*dp/2-1]
	_ = hi[rows*dp/4-1]
	_ = y[dp-1]
	_ = out[rows-1]
	if useAVX2 {
		u6RowsAVX2(&lo[0], &hi[0], &y[0], dp, rows, &out[0])
		return
	}
	for r := 0; r < rows; r++ {
		l, h := lo[r*dp/2:(r+1)*dp/2], hi[r*dp/4:(r+1)*dp/4]
		var a int32
		for c := 0; c < dp; c++ {
			a += u6At(l, h, c) * int32(y[c])
		}
		out[r] = a
	}
}

// bf16Dot is one bf16 row dotted with y in column order: m.logits' loop.
func bf16Dot(row []byte, y []float32) float32 {
	var a float32
	_ = row[2*len(y)-1]
	for j, v := range y {
		w := math.Float32frombits(uint32(row[2*j])<<16 | uint32(row[2*j+1])<<24)
		a += float32(v * w)
	}
	return a
}

// bf16Rows8 is bf16Dot on eight rows. Every row is at least len(y) wide.
func bf16Rows8(rows *[8][]byte, y []float32, out *[8]float32) {
	k8 := 0
	if useAVX2 && len(y) >= 8 {
		k8 = len(y) &^ 7
		var p [8]uintptr
		for i := range rows {
			_ = rows[i][2*len(y)-1]
			p[i] = uintptr(unsafe.Pointer(&rows[i][0]))
		}
		bf16Rows8AVX2(&p, &y[0], k8, out)
	} else {
		*out = [8]float32{}
	}
	if k8 == len(y) {
		return
	}
	for i := range rows {
		a := out[i]
		row := rows[i]
		for j := k8; j < len(y); j++ {
			w := math.Float32frombits(uint32(row[2*j])<<16 | uint32(row[2*j+1])<<24)
			a += float32(y[j] * w)
		}
		out[i] = a
	}
}

// axpy: dst[i] += float32(a*x[i]).
func axpy(dst, x []float32, a float32) {
	n := len(dst)
	_ = x[n-1]
	n8 := 0
	if useAVX2 && n >= 8 {
		n8 = n &^ 7
		axpyAVX2(&dst[0], &x[0], a, n8)
	}
	for i := n8; i < n; i++ {
		dst[i] += float32(a * x[i])
	}
}

// accV4 is four heads' value sums over sixteen dimensions: for t < n, in
// order, and k < 4, acc[k*16+i] += float32(w[k*wstride+t] * v[t*vstride+i]).
func accV4(acc, v []float32, vstride int, w []float32, wstride, n int) {
	if n <= 0 {
		return
	}
	_ = acc[63]
	_ = v[(n-1)*vstride+15]
	_ = w[3*wstride+n-1]
	if useAVX2 {
		accV4AVX2(&acc[0], &v[0], vstride, &w[0], wstride, n)
		return
	}
	for t := 0; t < n; t++ {
		row := v[t*vstride : t*vstride+16]
		for k := 0; k < 4; k++ {
			a := w[k*wstride+t]
			o := acc[k*16 : k*16+16]
			for i, x := range row {
				o[i] += float32(a * x)
			}
		}
	}
}

// expSoft is the softmax's exponent pass: s[t] = float32(math.Exp(float64(
// s[t]-mx))) and z = the sum of s in order, float32. mx is s's maximum, so
// every exponent is <= 0 or NaN.
func expSoft(s []float32, mx float32) float32 {
	var z float32
	n4 := 0
	if useExpFMA() {
		n4 = len(s) &^ 3
		if n4 > 0 {
			z = expSoftAVX2(&s[0], n4, mx, 0)
		}
	}
	for t := n4; t < len(s); t++ {
		e := float32(math.Exp(float64(s[t] - mx)))
		s[t] = e
		z += e
	}
	return z
}

// colDot: s[t] = sum over d < hd, in d order, of float32(q[d]*kt[d*stride+t]),
// for t < n.
func colDot(s, kt, q []float32, hd, n, stride int) {
	if n <= 0 {
		return
	}
	_ = kt[(hd-1)*stride+n-1]
	_ = q[hd-1]
	_ = s[n-1]
	n8 := 0
	if useAVX2 && n >= 8 && hd > 0 {
		n8 = n &^ 7
		colDotAVX2(&s[0], &kt[0], &q[0], hd, n8, stride)
	}
	for t := n8; t < n; t++ {
		var a float32
		for d := 0; d < hd; d++ {
			a += float32(q[d] * kt[d*stride+t])
		}
		s[t] = a
	}
}
