//go:build !amd64

package hodge

var useAVX2 = false

func setSIMD(bool) {}

func ternRowsAVX2(w *byte, q *int8, k32, stride, rows int, out *int32)    { panic("no AVX2") }
func i8RowsAVX2(w *int8, y *int16, k32, stride, rows int, out *int32)     { panic("no AVX2") }
func bf16Rows8AVX2(rows *[8]uintptr, y *float32, k8 int, out *[8]float32) { panic("no AVX2") }
func axpyAVX2(dst, x *float32, a float32, n int)                          { panic("no AVX2") }
func colDotAVX2(s, kt, q *float32, hd, n, stride int)                     { panic("no AVX2") }
func u6RowsAVX2(lo, hi *byte, y *int16, dp, rows int, out *int32)         { panic("no AVX2") }

func cpuPause() {}

func accV4AVX2(acc, v *float32, vstride int, w *float32, wstride, n int) { panic("no AVX2") }

func absMaxAVX2(y *float32, n int, mx float32) float32 { panic("no AVX2") }

func quantAVX2(y *float32, n int, s float32, q *int8) { panic("no AVX2") }

func expSoftAVX2(s *float32, n int, mx float32, z float32) float32 { panic("no AVX2") }

func useExpFMA() bool { return false }

func tern2RowsAVX2(w *byte, q0, q1 *int8, k32, stride, rows int, out0, out1 *int32) {
	panic("no AVX2")
}
