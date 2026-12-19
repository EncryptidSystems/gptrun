package hodge

import (
	"os"

	"golang.org/x/sys/cpu"
)

var hasAVX2 = cpu.X86.HasAVX2 && cpu.X86.HasAVX

// MODELRUN_SIMD=off runs the pure-Go loops. They give the same bits.
var useAVX2 = hasAVX2 && os.Getenv("MODELRUN_SIMD") != "off"

// setSIMD turns the assembly kernels on or off (tests compare the two).
func setSIMD(on bool) { useAVX2 = on && hasAVX2 }

//go:noescape
func ternRowsAVX2(w *byte, q *int8, k32, stride, rows int, out *int32)

//go:noescape
func i8RowsAVX2(w *int8, y *int16, k32, stride, rows int, out *int32)

//go:noescape
func bf16Rows8AVX2(rows *[8]uintptr, y *float32, k8 int, out *[8]float32)

//go:noescape
func axpyAVX2(dst, x *float32, a float32, n int)

//go:noescape
func colDotAVX2(s, kt, q *float32, hd, n, stride int)

//go:noescape
func u6RowsAVX2(lo, hi *byte, y *int16, dp, rows int, out *int32)

//go:noescape
func cpuPause()

//go:noescape
func accV4AVX2(acc, v *float32, vstride int, w *float32, wstride, n int)

//go:noescape
func absMaxAVX2(y *float32, n int, mx float32) float32

//go:noescape
func quantAVX2(y *float32, n int, s float32, q *int8)

//go:noescape
func expSoftAVX2(s *float32, n int, mx float32, z float32) float32

// useExpFMA: math.Exp takes its FMA path here (math's useFMA is
// HasAVX && HasFMA), which expSoftAVX2 follows.
func useExpFMA() bool { return useAVX2 && cpu.X86.HasFMA }

//go:noescape
func tern2RowsAVX2(w *byte, q0, q1 *int8, k32, stride, rows int, out0, out1 *int32)
