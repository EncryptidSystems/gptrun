#include "textflag.h"

// func ternRowsAVX2(w *byte, q *int8, k32, stride, rows int, out *int32)
//
// For each of rows packed rows (stride bytes apart), out[4r+j] is the sum
// over c < k32 of q[c] * ((w[c] >> 2j) & 3). k32 is a multiple of 32.
TEXT ·ternRowsAVX2(SB), NOSPLIT, $0-48
	MOVQ w+0(FP), SI
	MOVQ q+8(FP), DX
	MOVQ k32+16(FP), CX
	MOVQ stride+24(FP), R8
	MOVQ rows+32(FP), R9
	MOVQ out+40(FP), DI
	MOVQ $0x0303030303030303, AX
	MOVQ AX, X15
	VPBROADCASTQ X15, Y15
	MOVQ $0x0001000100010001, AX
	MOVQ AX, X14
	VPBROADCASTQ X14, Y14

	// Each VPMADDUBSW lane is two products of a code (0..3) and a q
	// (-128..127): |lane| <= 768. Up to 32 of them add in int16 (24576 <
	// 32767) before VPMADDWD widens the sums into the int32 accumulators.
trow:
	TESTQ R9, R9
	JZ    tdone
	VPXOR Y0, Y0, Y0
	VPXOR Y1, Y1, Y1
	VPXOR Y2, Y2, Y2
	VPXOR Y3, Y3, Y3
	XORQ  BX, BX

tblk:
	CMPQ  BX, CX
	JGE   tsum
	LEAQ  1024(BX), R10 // end of this block of 32 steps
	CMPQ  R10, CX
	CMOVQGT CX, R10
	VPXOR Y10, Y10, Y10
	VPXOR Y11, Y11, Y11
	VPXOR Y12, Y12, Y12
	VPXOR Y13, Y13, Y13

tcol:
	VMOVDQU    (SI)(BX*1), Y4
	VMOVDQU    (DX)(BX*1), Y5
	VPAND      Y15, Y4, Y6
	VPMADDUBSW Y5, Y6, Y6
	VPADDW     Y6, Y10, Y10
	VPSRLW     $2, Y4, Y7
	VPAND      Y15, Y7, Y7
	VPMADDUBSW Y5, Y7, Y7
	VPADDW     Y7, Y11, Y11
	VPSRLW     $4, Y4, Y8
	VPAND      Y15, Y8, Y8
	VPMADDUBSW Y5, Y8, Y8
	VPADDW     Y8, Y12, Y12
	VPSRLW     $6, Y4, Y9
	VPAND      Y15, Y9, Y9
	VPMADDUBSW Y5, Y9, Y9
	VPADDW     Y9, Y13, Y13
	ADDQ       $32, BX
	CMPQ       BX, R10
	JL         tcol

	VPMADDWD Y14, Y10, Y10
	VPADDD   Y10, Y0, Y0
	VPMADDWD Y14, Y11, Y11
	VPADDD   Y11, Y1, Y1
	VPMADDWD Y14, Y12, Y12
	VPADDD   Y12, Y2, Y2
	VPMADDWD Y14, Y13, Y13
	VPADDD   Y13, Y3, Y3
	JMP      tblk

tsum:
	VPHADDD      Y1, Y0, Y0
	VPHADDD      Y3, Y2, Y2
	VPHADDD      Y2, Y0, Y0
	VEXTRACTI128 $1, Y0, X1
	VPADDD       X1, X0, X0
	VMOVDQU      X0, (DI)
	ADDQ         $16, DI
	ADDQ         R8, SI
	DECQ         R9
	JMP          trow

tdone:
	VZEROUPPER
	RET

// func i8RowsAVX2(w *int8, y *int16, k32, stride, rows int, out *int32)
//
// out[r] is the sum over c < k32 of w[r*stride+c] * y[c]. k32 is a multiple
// of 32. Each int32 lane adds k32/16 products of two terms, so |y| <= 16383
// keeps it exact for k32 up to 8192.
TEXT ·i8RowsAVX2(SB), NOSPLIT, $0-48
	MOVQ w+0(FP), SI
	MOVQ y+8(FP), DX
	MOVQ k32+16(FP), CX
	MOVQ stride+24(FP), R8
	MOVQ rows+32(FP), R9
	MOVQ out+40(FP), DI

irow:
	TESTQ R9, R9
	JZ    idone
	VPXOR Y0, Y0, Y0
	VPXOR Y1, Y1, Y1
	XORQ  BX, BX

icol:
	CMPQ BX, CX
	JGE  isum
	VPMOVSXBW (SI)(BX*1), Y2
	VPMADDWD  (DX)(BX*2), Y2, Y2
	VPADDD    Y2, Y0, Y0
	VPMOVSXBW 16(SI)(BX*1), Y3
	VPMADDWD  32(DX)(BX*2), Y3, Y3
	VPADDD    Y3, Y1, Y1
	ADDQ      $32, BX
	JMP       icol

isum:
	VPADDD       Y1, Y0, Y0
	VEXTRACTI128 $1, Y0, X1
	VPADDD       X1, X0, X0
	VPSHUFD      $0x4e, X0, X1
	VPADDD       X1, X0, X0
	VPSHUFD      $0xb1, X0, X1
	VPADDD       X1, X0, X0
	VMOVSS       X0, (DI)
	ADDQ         $4, DI
	ADDQ         R8, SI
	DECQ         R9
	JMP          irow

idone:
	VZEROUPPER
	RET

// func bf16Rows8AVX2(rows *[8]uintptr, y *float32, k8 int, out *[8]float32)
//
// Lane i of out is row i dotted with y over the first k8 columns, in column
// order: acc = acc + float32(y[j]*w[j]), one rounding for the product and one
// for the sum, exactly the scalar loop. Each 8x8 block of bf16 is transposed
// in registers so a lane walks its own row. k8 is a multiple of 8.
TEXT ·bf16Rows8AVX2(SB), NOSPLIT, $0-32
	MOVQ rows+0(FP), R11
	MOVQ y+8(FP), R10
	MOVQ k8+16(FP), R12
	MOVQ 0(R11), AX
	MOVQ 8(R11), BX
	MOVQ 16(R11), CX
	MOVQ 24(R11), DX
	MOVQ 32(R11), SI
	MOVQ 40(R11), DI
	MOVQ 48(R11), R8
	MOVQ 56(R11), R9
	SHLQ $1, R12        // bytes of bf16 to walk
	XORQ R13, R13
	VXORPS Y15, Y15, Y15

bblk:
	CMPQ R13, R12
	JGE  bdone
	VMOVDQU (AX)(R13*1), X0
	VMOVDQU (BX)(R13*1), X1
	VMOVDQU (CX)(R13*1), X2
	VMOVDQU (DX)(R13*1), X3
	VMOVDQU (SI)(R13*1), X4
	VMOVDQU (DI)(R13*1), X5
	VMOVDQU (R8)(R13*1), X6
	VMOVDQU (R9)(R13*1), X7

	// words: A0..A7
	VPUNPCKLWD X1, X0, X8
	VPUNPCKHWD X1, X0, X0
	VPUNPCKLWD X3, X2, X9
	VPUNPCKHWD X3, X2, X2
	VPUNPCKLWD X5, X4, X10
	VPUNPCKHWD X5, X4, X4
	VPUNPCKLWD X7, X6, X11
	VPUNPCKHWD X7, X6, X6
	// A0=X8 A1=X0 A2=X9 A3=X2 A4=X10 A5=X4 A6=X11 A7=X6

	// dwords: B0..B7
	VPUNPCKLDQ X9, X8, X1
	VPUNPCKHDQ X9, X8, X3
	VPUNPCKLDQ X2, X0, X5
	VPUNPCKHDQ X2, X0, X7
	VPUNPCKLDQ X11, X10, X8
	VPUNPCKHDQ X11, X10, X9
	VPUNPCKLDQ X6, X4, X0
	VPUNPCKHDQ X6, X4, X2
	// B0=X1 B1=X3 B2=X5 B3=X7 B4=X8 B5=X9 B6=X0 B7=X2

	// qwords: column c of the eight rows
	VPUNPCKLQDQ X8, X1, X4
	VPUNPCKHQDQ X8, X1, X6
	VPUNPCKLQDQ X9, X3, X10
	VPUNPCKHQDQ X9, X3, X11
	VPUNPCKLQDQ X0, X5, X1
	VPUNPCKHQDQ X0, X5, X3
	VPUNPCKLQDQ X2, X7, X8
	VPUNPCKHQDQ X2, X7, X9
	// c0=X4 c1=X6 c2=X10 c3=X11 c4=X1 c5=X3 c6=X8 c7=X9

	VPMOVZXWD    X4, Y12
	VPSLLD       $16, Y12, Y12
	VBROADCASTSS 0(R10), Y13
	VMULPS       Y13, Y12, Y12
	VADDPS       Y12, Y15, Y15

	VPMOVZXWD    X6, Y12
	VPSLLD       $16, Y12, Y12
	VBROADCASTSS 4(R10), Y13
	VMULPS       Y13, Y12, Y12
	VADDPS       Y12, Y15, Y15

	VPMOVZXWD    X10, Y12
	VPSLLD       $16, Y12, Y12
	VBROADCASTSS 8(R10), Y13
	VMULPS       Y13, Y12, Y12
	VADDPS       Y12, Y15, Y15

	VPMOVZXWD    X11, Y12
	VPSLLD       $16, Y12, Y12
	VBROADCASTSS 12(R10), Y13
	VMULPS       Y13, Y12, Y12
	VADDPS       Y12, Y15, Y15

	VPMOVZXWD    X1, Y12
	VPSLLD       $16, Y12, Y12
	VBROADCASTSS 16(R10), Y13
	VMULPS       Y13, Y12, Y12
	VADDPS       Y12, Y15, Y15

	VPMOVZXWD    X3, Y12
	VPSLLD       $16, Y12, Y12
	VBROADCASTSS 20(R10), Y13
	VMULPS       Y13, Y12, Y12
	VADDPS       Y12, Y15, Y15

	VPMOVZXWD    X8, Y12
	VPSLLD       $16, Y12, Y12
	VBROADCASTSS 24(R10), Y13
	VMULPS       Y13, Y12, Y12
	VADDPS       Y12, Y15, Y15

	VPMOVZXWD    X9, Y12
	VPSLLD       $16, Y12, Y12
	VBROADCASTSS 28(R10), Y13
	VMULPS       Y13, Y12, Y12
	VADDPS       Y12, Y15, Y15

	ADDQ $16, R13
	ADDQ $32, R10
	JMP  bblk

bdone:
	MOVQ    out+24(FP), R11
	VMOVUPS Y15, (R11)
	VZEROUPPER
	RET

// func axpyAVX2(dst, x *float32, a float32, n int)
//
// dst[i] = dst[i] + float32(a*x[i]) for i < n, n a multiple of 8. Each lane
// is one i, so the result is the scalar loop's.
TEXT ·axpyAVX2(SB), NOSPLIT, $0-32
	MOVQ         dst+0(FP), DI
	MOVQ         x+8(FP), SI
	VBROADCASTSS a+16(FP), Y1
	MOVQ         n+24(FP), CX
	XORQ         BX, BX

aloop:
	CMPQ    BX, CX
	JGE     adone
	VMOVUPS (SI)(BX*4), Y2
	VMULPS  Y1, Y2, Y2
	VADDPS  (DI)(BX*4), Y2, Y2
	VMOVUPS Y2, (DI)(BX*4)
	ADDQ    $8, BX
	JMP     aloop

adone:
	VZEROUPPER
	RET

// func colDotAVX2(s, kt, q *float32, hd, n, stride int)
//
// For t < n (a multiple of 8): s[t] = sum over d < hd, in d order, of
// float32(q[d]*kt[d*stride+t]). kt is a key block stored dimension-major, so
// eight positions are eight lanes and each lane is the scalar loop.
TEXT ·colDotAVX2(SB), NOSPLIT, $0-48
	MOVQ s+0(FP), DI
	MOVQ kt+8(FP), SI
	MOVQ q+16(FP), DX
	MOVQ hd+24(FP), R8
	MOVQ n+32(FP), CX
	MOVQ stride+40(FP), R9
	SHLQ $2, R9
	XORQ BX, BX

	// 32 positions at a time: four independent chains.
c4blk:
	LEAQ   32(BX), AX
	CMPQ   AX, CX
	JG     cblk
	VXORPS Y0, Y0, Y0
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	LEAQ   (SI)(BX*4), R10
	MOVQ   DX, R11
	MOVQ   R8, R12

c4dim:
	TESTQ        R12, R12
	JZ           c4store
	VBROADCASTSS (R11), Y1
	VMULPS       (R10), Y1, Y2
	VADDPS       Y2, Y0, Y0
	VMULPS       32(R10), Y1, Y6
	VADDPS       Y6, Y3, Y3
	VMULPS       64(R10), Y1, Y7
	VADDPS       Y7, Y4, Y4
	VMULPS       96(R10), Y1, Y8
	VADDPS       Y8, Y5, Y5
	ADDQ         R9, R10
	ADDQ         $4, R11
	DECQ         R12
	JMP          c4dim

c4store:
	VMOVUPS Y0, (DI)(BX*4)
	VMOVUPS Y3, 32(DI)(BX*4)
	VMOVUPS Y4, 64(DI)(BX*4)
	VMOVUPS Y5, 96(DI)(BX*4)
	ADDQ    $32, BX
	JMP     c4blk

cblk:
	CMPQ   BX, CX
	JGE    cdone
	VXORPS Y0, Y0, Y0
	LEAQ   (SI)(BX*4), R10
	MOVQ   DX, R11
	MOVQ   R8, R12

cdim:
	TESTQ        R12, R12
	JZ           cstore
	VBROADCASTSS (R11), Y1
	VMULPS       (R10), Y1, Y2
	VADDPS       Y2, Y0, Y0
	ADDQ         R9, R10
	ADDQ         $4, R11
	DECQ         R12
	JMP          cdim

cstore:
	VMOVUPS Y0, (DI)(BX*4)
	ADDQ    $8, BX
	JMP     cblk

cdone:
	VZEROUPPER
	RET

// func u6RowsAVX2(lo, hi *byte, y *int16, dp, rows int, out *int32)
//
// Six-bit codes u in [0, 63], split into a nibble plane (dp/2 bytes a row)
// and a 2-bit plane (dp/4 bytes a row). Two streams measured faster than one
// interleaved row record. In each block of 64 columns, nibble
// byte i holds column i (low) and i+32 (high); 2-bit byte i holds columns i,
// i+16, i+32, i+48. out[r] = sum over c < dp of u[r][c] * y[c]. dp is a
// multiple of 64; |y| <= 16383 keeps each int32 lane exact for dp < 65536.
TEXT ·u6RowsAVX2(SB), NOSPLIT, $0-48
	MOVQ lo+0(FP), SI
	MOVQ hi+8(FP), R11
	MOVQ y+16(FP), DX
	MOVQ dp+24(FP), CX
	MOVQ rows+32(FP), R9
	MOVQ out+40(FP), DI
	MOVQ $0x000f000f000f000f, AX
	MOVQ AX, X15
	VPBROADCASTQ X15, Y15
	MOVQ $0x0030003000300030, AX
	MOVQ AX, X14
	VPBROADCASTQ X14, Y14
	MOVQ CX, R8
	SHRQ $1, R8         // nibble bytes a row
	MOVQ CX, R12
	SHRQ $2, R12        // 2-bit bytes a row

urow:
	TESTQ R9, R9
	JZ    udone
	VPXOR Y0, Y0, Y0
	VPXOR Y1, Y1, Y1
	XORQ  BX, BX
	XORQ  R10, R10
	MOVQ  DX, R13

ublk:
	CMPQ      BX, R8
	JGE       usum
	VPMOVZXBW (SI)(BX*1), Y2
	VPMOVZXBW 16(SI)(BX*1), Y3
	VPMOVZXBW (R11)(R10*1), Y4

	VPAND    Y15, Y2, Y5
	VPSLLW   $4, Y4, Y6
	VPAND    Y14, Y6, Y6
	VPOR     Y6, Y5, Y5
	VPMADDWD (R13), Y5, Y5
	VPADDD   Y5, Y0, Y0

	VPAND    Y15, Y3, Y5
	VPSLLW   $2, Y4, Y6
	VPAND    Y14, Y6, Y6
	VPOR     Y6, Y5, Y5
	VPMADDWD 32(R13), Y5, Y5
	VPADDD   Y5, Y1, Y1

	VPSRLW   $4, Y2, Y5
	VPAND    Y14, Y4, Y6
	VPOR     Y6, Y5, Y5
	VPMADDWD 64(R13), Y5, Y5
	VPADDD   Y5, Y0, Y0

	VPSRLW   $4, Y3, Y5
	VPSRLW   $2, Y4, Y6
	VPAND    Y14, Y6, Y6
	VPOR     Y6, Y5, Y5
	VPMADDWD 96(R13), Y5, Y5
	VPADDD   Y5, Y1, Y1

	ADDQ $32, BX
	ADDQ $16, R10
	ADDQ $128, R13
	JMP  ublk

usum:
	VPADDD       Y1, Y0, Y0
	VEXTRACTI128 $1, Y0, X1
	VPADDD       X1, X0, X0
	VPSHUFD      $0x4e, X0, X1
	VPADDD       X1, X0, X0
	VPSHUFD      $0xb1, X0, X1
	VPADDD       X1, X0, X0
	VMOVSS       X0, (DI)
	ADDQ         $4, DI
	ADDQ         R8, SI
	ADDQ         R12, R11
	DECQ         R9
	JMP          urow

udone:
	VZEROUPPER
	RET

// func cpuPause()
//
// A spinning worker's wait: PAUSE leaves the core's issue slots to the
// hyperthread sibling, which may be the thread doing the serial work.
TEXT ·cpuPause(SB), NOSPLIT, $0-0
	PAUSE
	PAUSE
	PAUSE
	PAUSE
	RET

// func accV4AVX2(acc, v *float32, vstride int, w *float32, wstride, n int)
//
// Four query heads of one group, sixteen value dimensions: for t < n and
// k < 4, acc[k*16+i] = acc[k*16+i] + float32(w[k*wstride+t] * v[t*vstride+i]),
// t in order. Each lane is one (head, dimension), the scalar loop.
TEXT ·accV4AVX2(SB), NOSPLIT, $0-48
	MOVQ acc+0(FP), DI
	MOVQ v+8(FP), SI
	MOVQ vstride+16(FP), R8
	SHLQ $2, R8
	MOVQ w+24(FP), DX
	MOVQ wstride+32(FP), R9
	SHLQ $2, R9
	MOVQ n+40(FP), CX
	VMOVUPS 0(DI), Y0
	VMOVUPS 32(DI), Y1
	VMOVUPS 64(DI), Y2
	VMOVUPS 96(DI), Y3
	VMOVUPS 128(DI), Y4
	VMOVUPS 160(DI), Y5
	VMOVUPS 192(DI), Y6
	VMOVUPS 224(DI), Y7
	LEAQ (DX)(R9*1), R10
	LEAQ (R10)(R9*1), R11
	LEAQ (R11)(R9*1), R12
	XORQ BX, BX

vloop:
	CMPQ         BX, CX
	JGE          vdone
	VMOVUPS      (SI), Y8
	VMOVUPS      32(SI), Y9
	VBROADCASTSS (DX)(BX*4), Y10
	VMULPS       Y10, Y8, Y11
	VADDPS       Y11, Y0, Y0
	VMULPS       Y10, Y9, Y11
	VADDPS       Y11, Y1, Y1
	VBROADCASTSS (R10)(BX*4), Y10
	VMULPS       Y10, Y8, Y11
	VADDPS       Y11, Y2, Y2
	VMULPS       Y10, Y9, Y11
	VADDPS       Y11, Y3, Y3
	VBROADCASTSS (R11)(BX*4), Y10
	VMULPS       Y10, Y8, Y11
	VADDPS       Y11, Y4, Y4
	VMULPS       Y10, Y9, Y11
	VADDPS       Y11, Y5, Y5
	VBROADCASTSS (R12)(BX*4), Y10
	VMULPS       Y10, Y8, Y11
	VADDPS       Y11, Y6, Y6
	VMULPS       Y10, Y9, Y11
	VADDPS       Y11, Y7, Y7
	ADDQ         R8, SI
	INCQ         BX
	JMP          vloop

vdone:
	VMOVUPS Y0, 0(DI)
	VMOVUPS Y1, 32(DI)
	VMOVUPS Y2, 64(DI)
	VMOVUPS Y3, 96(DI)
	VMOVUPS Y4, 128(DI)
	VMOVUPS Y5, 160(DI)
	VMOVUPS Y6, 192(DI)
	VMOVUPS Y7, 224(DI)
	VZEROUPPER
	RET

// func absMaxAVX2(y *float32, n int, mx float32) float32
//
// max(mx, |y[i]|) for i < n, n a multiple of 8. A NaN never wins, as in the
// scalar compare: VMAXPS returns its second source (mx) when either is NaN.
TEXT ·absMaxAVX2(SB), NOSPLIT, $0-28
	MOVQ         y+0(FP), SI
	MOVQ         n+8(FP), CX
	VBROADCASTSS mx+16(FP), Y0
	MOVL         $0x7fffffff, AX
	MOVL         AX, X15
	VPBROADCASTD X15, Y15
	XORQ         BX, BX

amloop:
	CMPQ    BX, CX
	JGE     amdone
	VANDPS  (SI)(BX*4), Y15, Y1
	VMAXPS  Y0, Y1, Y0
	ADDQ    $8, BX
	JMP     amloop

amdone:
	VEXTRACTF128 $1, Y0, X1
	VMAXPS       X0, X1, X0
	VPERMILPS    $0x4e, X0, X1
	VMAXPS       X0, X1, X0
	VPERMILPS    $0xb1, X0, X1
	VMAXPS       X0, X1, X0
	VMOVSS       X0, ret+24(FP)
	VZEROUPPER
	RET

// func quantAVX2(y *float32, n int, s float32, q *int8)
//
// q[i] = int8(int32(float64(y[i]*s) + copysign(0.5, ...))) for i < n, n a
// multiple of 8: quant's arithmetic lane by lane. The caller has |y[i]*s|
// below 128, or NaN (truncated to 0x80000000, whose low byte is 0, as in Go).
TEXT ·quantAVX2(SB), NOSPLIT, $0-32
	MOVQ         y+0(FP), SI
	MOVQ         n+8(FP), CX
	VBROADCASTSS s+16(FP), Y0
	MOVQ         q+24(FP), DI
	MOVQ         $0x8000000000000000, AX
	MOVQ         AX, X14
	VPBROADCASTQ X14, Y14 // sign bit
	MOVQ         $0x3fe0000000000000, AX
	MOVQ         AX, X13
	VPBROADCASTQ X13, Y13 // 0.5
	MOVQ         $0x0c080400, AX
	MOVQ         AX, X12 // low byte of each dword, into dword 0
	XORQ         BX, BX

qloop:
	CMPQ       BX, CX
	JGE        qdone
	VMULPS     (SI)(BX*4), Y0, Y1
	VCVTPS2PD  X1, Y2
	VEXTRACTF128 $1, Y1, X1
	VCVTPS2PD  X1, Y3
	VANDPD     Y14, Y2, Y4
	VORPD      Y13, Y4, Y4
	VADDPD     Y4, Y2, Y2
	VANDPD     Y14, Y3, Y4
	VORPD      Y13, Y4, Y4
	VADDPD     Y4, Y3, Y3
	VCVTTPD2DQY Y2, X2
	VCVTTPD2DQY Y3, X3
	VPSHUFB    X12, X2, X2
	VPSHUFB    X12, X3, X3
	VPUNPCKLDQ X3, X2, X2
	VMOVQ      X2, (DI)(BX*1)
	ADDQ       $8, BX
	JMP        qloop

qdone:
	VZEROUPPER
	RET


// Go's math.Exp (exp_amd64.s, its FMA path), four lanes at a time, for the
// softmax: x = float64(s[t] - mx) <= 0 or NaN.
DATA expk<>+0(SB)/8, $0.69314718055966295651160180568695068359375
DATA expk<>+8(SB)/8, $0.69314718055966295651160180568695068359375
DATA expk<>+16(SB)/8, $0.69314718055966295651160180568695068359375
DATA expk<>+24(SB)/8, $0.69314718055966295651160180568695068359375
DATA expk<>+32(SB)/8, $0.28235290563031577122588448175013436025525412068e-12
DATA expk<>+40(SB)/8, $0.28235290563031577122588448175013436025525412068e-12
DATA expk<>+48(SB)/8, $0.28235290563031577122588448175013436025525412068e-12
DATA expk<>+56(SB)/8, $0.28235290563031577122588448175013436025525412068e-12
DATA expk<>+64(SB)/8, $1.4426950408889634073599246810018920
DATA expk<>+72(SB)/8, $1.4426950408889634073599246810018920
DATA expk<>+80(SB)/8, $1.4426950408889634073599246810018920
DATA expk<>+88(SB)/8, $1.4426950408889634073599246810018920
DATA expk<>+96(SB)/8, $0.0625
DATA expk<>+104(SB)/8, $0.0625
DATA expk<>+112(SB)/8, $0.0625
DATA expk<>+120(SB)/8, $0.0625
DATA expk<>+128(SB)/8, $2.4801587301587301587e-5
DATA expk<>+136(SB)/8, $2.4801587301587301587e-5
DATA expk<>+144(SB)/8, $2.4801587301587301587e-5
DATA expk<>+152(SB)/8, $2.4801587301587301587e-5
DATA expk<>+160(SB)/8, $1.9841269841269841270e-4
DATA expk<>+168(SB)/8, $1.9841269841269841270e-4
DATA expk<>+176(SB)/8, $1.9841269841269841270e-4
DATA expk<>+184(SB)/8, $1.9841269841269841270e-4
DATA expk<>+192(SB)/8, $1.3888888888888888889e-3
DATA expk<>+200(SB)/8, $1.3888888888888888889e-3
DATA expk<>+208(SB)/8, $1.3888888888888888889e-3
DATA expk<>+216(SB)/8, $1.3888888888888888889e-3
DATA expk<>+224(SB)/8, $8.3333333333333333333e-3
DATA expk<>+232(SB)/8, $8.3333333333333333333e-3
DATA expk<>+240(SB)/8, $8.3333333333333333333e-3
DATA expk<>+248(SB)/8, $8.3333333333333333333e-3
DATA expk<>+256(SB)/8, $4.1666666666666666667e-2
DATA expk<>+264(SB)/8, $4.1666666666666666667e-2
DATA expk<>+272(SB)/8, $4.1666666666666666667e-2
DATA expk<>+280(SB)/8, $4.1666666666666666667e-2
DATA expk<>+288(SB)/8, $1.6666666666666666667e-1
DATA expk<>+296(SB)/8, $1.6666666666666666667e-1
DATA expk<>+304(SB)/8, $1.6666666666666666667e-1
DATA expk<>+312(SB)/8, $1.6666666666666666667e-1
DATA expk<>+320(SB)/8, $0.5
DATA expk<>+328(SB)/8, $0.5
DATA expk<>+336(SB)/8, $0.5
DATA expk<>+344(SB)/8, $0.5
DATA expk<>+352(SB)/8, $1.0
DATA expk<>+360(SB)/8, $1.0
DATA expk<>+368(SB)/8, $1.0
DATA expk<>+376(SB)/8, $1.0
DATA expk<>+384(SB)/8, $2.0
DATA expk<>+392(SB)/8, $2.0
DATA expk<>+400(SB)/8, $2.0
DATA expk<>+408(SB)/8, $2.0
DATA expk<>+416(SB)/8, $-200.0
DATA expk<>+424(SB)/8, $-200.0
DATA expk<>+432(SB)/8, $-200.0
DATA expk<>+440(SB)/8, $-200.0
DATA expk<>+448(SB)/8, $0x3ff
DATA expk<>+456(SB)/8, $0x3ff
DATA expk<>+464(SB)/8, $0x3ff
DATA expk<>+472(SB)/8, $0x3ff
GLOBL expk<>(SB), RODATA, $480

// func expSoftAVX2(s *float32, n int, mx float32, z float32) float32
//
// For t < n (a multiple of 4): s[t] = float32(math.Exp(float64(s[t]-mx))),
// z += s[t] in t order; returns z. Lanes below -200 give float32 0 (their
// exp is under 2^-288) and NaN lanes give x, as math.Exp does; the rest run
// math.Exp's operations in its order. Needs FMA, as math.Exp's path does.
TEXT ·expSoftAVX2(SB), NOSPLIT, $0-28
	MOVQ         s+0(FP), SI
	MOVQ         n+8(FP), CX
	VBROADCASTSS mx+16(FP), X15
	VMOVSS       z+20(FP), X14
	XORQ         BX, BX

eloop:
	CMPQ BX, CX
	JGE  edone
	VMOVUPS   (SI)(BX*4), X0
	VSUBPS    X15, X0, X0
	VCVTPS2PD X0, Y0             // x
	VMOVAPD   Y0, Y13            // keep x

	VMULPD    expk<>+64(SB), Y0, Y1
	VCVTPD2DQY Y1, X12           // exponent, rounded to nearest
	VCVTDQ2PD X12, Y1
	VMOVUPD   expk<>+0(SB), Y2
	VFNMADD231PD Y2, Y1, Y0      // x -= e*LN2U
	VMOVUPD   expk<>+32(SB), Y2
	VFNMADD231PD Y2, Y1, Y0      // x -= e*LN2L
	VMULPD    expk<>+96(SB), Y0, Y0
	VMOVUPD   expk<>+128(SB), Y1
	VFMADD213PD expk<>+160(SB), Y0, Y1
	VFMADD213PD expk<>+192(SB), Y0, Y1
	VFMADD213PD expk<>+224(SB), Y0, Y1
	VFMADD213PD expk<>+256(SB), Y0, Y1
	VFMADD213PD expk<>+288(SB), Y0, Y1
	VFMADD213PD expk<>+320(SB), Y0, Y1
	VFMADD213PD expk<>+352(SB), Y0, Y1
	VMULPD    Y1, Y0, Y0
	VADDPD    expk<>+384(SB), Y0, Y1
	VMULPD    Y1, Y0, Y0
	VADDPD    expk<>+384(SB), Y0, Y1
	VMULPD    Y1, Y0, Y0
	VADDPD    expk<>+384(SB), Y0, Y1
	VMULPD    Y1, Y0, Y0
	VADDPD    expk<>+384(SB), Y0, Y1
	VFMADD213PD expk<>+352(SB), Y1, Y0

	VPMOVSXDQ X12, Y2
	VPADDQ    expk<>+448(SB), Y2, Y2
	VPSLLQ    $52, Y2, Y2
	VMULPD    Y2, Y0, Y0         // fr * 2^e

	VCMPPD    $0x11, expk<>+416(SB), Y13, Y3 // x < -200 (ordered)
	VANDNPD   Y0, Y3, Y0
	VCMPPD    $3, Y13, Y13, Y3   // NaN
	VBLENDVPD Y3, Y13, Y0, Y0

	VCVTPD2PSY Y0, X0
	VMOVUPS   X0, (SI)(BX*4)
	VADDSS    X0, X14, X14
	VMOVSHDUP X0, X1
	VADDSS    X1, X14, X14
	VPERMILPS $0x4e, X0, X1
	VADDSS    X1, X14, X14
	VPERMILPS $0xff, X0, X1
	VADDSS    X1, X14, X14
	ADDQ      $4, BX
	JMP       eloop

edone:
	VMOVSS     X14, ret+24(FP)
	VZEROUPPER
	RET

// func tern2RowsAVX2(w *byte, q0, q1 *int8, k32, stride, rows int, out0, out1 *int32)
//
// ternRowsAVX2 for two tokens at once: each weight load and code split serves
// both. The int32 sums wait in a 256-byte frame between blocks of 32 steps.
TEXT ·tern2RowsAVX2(SB), NOSPLIT, $256-64
	MOVQ w+0(FP), SI
	MOVQ q0+8(FP), DX
	MOVQ q1+16(FP), R11
	MOVQ k32+24(FP), CX
	MOVQ stride+32(FP), R8
	MOVQ rows+40(FP), R9
	MOVQ out0+48(FP), DI
	MOVQ out1+56(FP), R12
	MOVQ $0x0303030303030303, AX
	MOVQ AX, X15
	VPBROADCASTQ X15, Y15
	MOVQ $0x0001000100010001, AX
	MOVQ AX, X14
	VPBROADCASTQ X14, Y14

t2row:
	TESTQ R9, R9
	JZ    t2done
	VPXOR   Y0, Y0, Y0
	VMOVDQU Y0, 0(SP)
	VMOVDQU Y0, 32(SP)
	VMOVDQU Y0, 64(SP)
	VMOVDQU Y0, 96(SP)
	VMOVDQU Y0, 128(SP)
	VMOVDQU Y0, 160(SP)
	VMOVDQU Y0, 192(SP)
	VMOVDQU Y0, 224(SP)
	XORQ    BX, BX

t2blk:
	CMPQ    BX, CX
	JGE     t2sum
	LEAQ    1024(BX), R10
	CMPQ    R10, CX
	CMOVQGT CX, R10
	VPXOR   Y6, Y6, Y6
	VPXOR   Y7, Y7, Y7
	VPXOR   Y8, Y8, Y8
	VPXOR   Y9, Y9, Y9
	VPXOR   Y10, Y10, Y10
	VPXOR   Y11, Y11, Y11
	VPXOR   Y12, Y12, Y12
	VPXOR   Y13, Y13, Y13

t2col:
	VMOVDQU    (SI)(BX*1), Y0
	VMOVDQU    (DX)(BX*1), Y1
	VMOVDQU    (R11)(BX*1), Y2
	VPAND      Y15, Y0, Y3
	VPMADDUBSW Y1, Y3, Y4
	VPADDW     Y4, Y6, Y6
	VPMADDUBSW Y2, Y3, Y3
	VPADDW     Y3, Y10, Y10
	VPSRLW     $2, Y0, Y3
	VPAND      Y15, Y3, Y3
	VPMADDUBSW Y1, Y3, Y4
	VPADDW     Y4, Y7, Y7
	VPMADDUBSW Y2, Y3, Y3
	VPADDW     Y3, Y11, Y11
	VPSRLW     $4, Y0, Y3
	VPAND      Y15, Y3, Y3
	VPMADDUBSW Y1, Y3, Y4
	VPADDW     Y4, Y8, Y8
	VPMADDUBSW Y2, Y3, Y3
	VPADDW     Y3, Y12, Y12
	VPSRLW     $6, Y0, Y3
	VPAND      Y15, Y3, Y3
	VPMADDUBSW Y1, Y3, Y4
	VPADDW     Y4, Y9, Y9
	VPMADDUBSW Y2, Y3, Y3
	VPADDW     Y3, Y13, Y13
	ADDQ       $32, BX
	CMPQ       BX, R10
	JL         t2col

	VPMADDWD Y14, Y6, Y6
	VPADDD   0(SP), Y6, Y6
	VMOVDQU  Y6, 0(SP)
	VPMADDWD Y14, Y7, Y7
	VPADDD   32(SP), Y7, Y7
	VMOVDQU  Y7, 32(SP)
	VPMADDWD Y14, Y8, Y8
	VPADDD   64(SP), Y8, Y8
	VMOVDQU  Y8, 64(SP)
	VPMADDWD Y14, Y9, Y9
	VPADDD   96(SP), Y9, Y9
	VMOVDQU  Y9, 96(SP)
	VPMADDWD Y14, Y10, Y10
	VPADDD   128(SP), Y10, Y10
	VMOVDQU  Y10, 128(SP)
	VPMADDWD Y14, Y11, Y11
	VPADDD   160(SP), Y11, Y11
	VMOVDQU  Y11, 160(SP)
	VPMADDWD Y14, Y12, Y12
	VPADDD   192(SP), Y12, Y12
	VMOVDQU  Y12, 192(SP)
	VPMADDWD Y14, Y13, Y13
	VPADDD   224(SP), Y13, Y13
	VMOVDQU  Y13, 224(SP)
	JMP      t2blk

t2sum:
	VMOVDQU      0(SP), Y0
	VMOVDQU      32(SP), Y1
	VMOVDQU      64(SP), Y2
	VMOVDQU      96(SP), Y3
	VPHADDD      Y1, Y0, Y0
	VPHADDD      Y3, Y2, Y2
	VPHADDD      Y2, Y0, Y0
	VEXTRACTI128 $1, Y0, X1
	VPADDD       X1, X0, X0
	VMOVDQU      X0, (DI)
	VMOVDQU      128(SP), Y0
	VMOVDQU      160(SP), Y1
	VMOVDQU      192(SP), Y2
	VMOVDQU      224(SP), Y3
	VPHADDD      Y1, Y0, Y0
	VPHADDD      Y3, Y2, Y2
	VPHADDD      Y2, Y0, Y0
	VEXTRACTI128 $1, Y0, X1
	VPADDD       X1, X0, X0
	VMOVDQU      X0, (R12)
	ADDQ         $16, DI
	ADDQ         $16, R12
	ADDQ         R8, SI
	DECQ         R9
	JMP          t2row

t2done:
	VZEROUPPER
	RET
