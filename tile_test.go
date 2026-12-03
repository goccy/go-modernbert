package modernbert

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// TestTileGemm runs the tile GEMM through the architecture's pack and
// quantize functions against a float32 reference, for the GEMM shape
// (weights packed once) and the attention shapes (blocks spaced out by a
// larger stride, unsigned probabilities).
func TestTileGemm(t *testing.T) {
	kt := testKernels(t).tile
	if kt == nil {
		t.Skip("no int8 tile")
	}
	t.Logf("cols=%d kt.actOffset=%d actLevels=%v kt.probLevels=%v", kt.cols, kt.actOffset, kt.actLevels, kt.probLevels)
	for _, tc := range []struct{ k, ncb int }{{8, 1}, {64, 3}, {512, 5}, {2048, 2}} {
		t.Run(fmt.Sprintf("k=%d/ncb=%d", tc.k, tc.ncb), func(t *testing.T) {
			rng := rand.New(rand.NewSource(1))
			rows, cols := tileRows, kt.cols*tc.ncb
			x := make([]float32, rows*tc.k)
			w := make([]float32, cols*tc.k)
			for i := range x {
				x[i] = float32(rng.NormFloat64())
			}
			for i := range w {
				w[i] = float32(rng.NormFloat64())
			}
			// Weights: quantized per row like a Linear, packed once.
			l := Linear{Out: cols, In: tc.k, W: w}
			quantizeLinear(&l, kt.weightLevels)
			packed := make([]byte, cols*tc.k)
			corr := make([]int32, cols)
			kt.packB(l.W8, cols, tc.k, kt.actOffset, packed, corr)
			a := make([]byte, rows*tc.k)
			xs := make([]float32, rows)
			kt.quantA(&x[0], tc.k, tc.k, &a[0], &xs[0])
			stride := cols + 3
			out := make([]float32, rows*stride)
			kt.gemm(&a[0], &packed[0], tc.k, tc.ncb, kt.cols*tc.k, &xs[0], &l.Scale[0], &corr[0], &out[0], stride)
			assertClose(t, "gemm", x, w, rows, cols, tc.k, out, stride, 3e-2)

			// Attention shapes: B from quantizeTileB with blocks spaced out,
			// A as probabilities in [0, 1].
			gap := 2 * kt.cols * tc.k
			spaced := make([]byte, tc.ncb*gap)
			corr2 := make([]int32, cols)
			ws2 := make([]float32, cols)
			tmp := make([]int8, cols*tc.k)
			for cb := 0; cb < tc.ncb; cb++ {
				kt.quantB(w[cb*kt.cols*tc.k:], kt.cols, tc.k, tc.k, 0, kt.valueLevels, spaced[cb*gap:], corr2[cb*kt.cols:], ws2[cb*kt.cols:], tmp)
			}
			p := make([]float32, rows*tc.k)
			for i := range p {
				p[i] = rng.Float32()
			}
			probs := make([]byte, rows*tc.k)
			kt.quantProbs(&p[0], tc.k, tc.k, &probs[0])
			ps := make([]float32, rows)
			for r := range ps {
				ps[r] = 1 / kt.probLevels
			}
			kt.gemmProbs(&probs[0], &spaced[0], tc.k, tc.ncb, gap, &ps[0], &ws2[0], &corr2[0], &out[0], stride)
			assertClose(t, "probs", p, w, rows, cols, tc.k, out, stride, 3e-2)
		})
	}
}

// TestTileGemmExtremes runs the tile GEMM with every operand at its
// largest magnitude, where a pair of products comes closest to the int16
// sum of VPMADDUBSW: activations at ±actLevels against weights at
// ±weightLevels, and softmax weights at probLevels against values at
// ±valueLevels. Each row of x and w is all +1 or all -1, so the exact
// result is ±k.
func TestTileGemmExtremes(t *testing.T) {
	kt := testKernels(t).tile
	if kt == nil {
		t.Skip("no int8 tile")
	}
	const k, ncb = 512, 2
	rows, cols := tileRows, kt.cols*ncb
	sign := func(i int) float32 { return float32(1 - 2*(i%2)) }
	x := make([]float32, rows*k)
	for r := 0; r < rows; r++ {
		for c := 0; c < k; c++ {
			x[r*k+c] = sign(r)
		}
	}
	w := make([]float32, cols*k)
	for n := 0; n < cols; n++ {
		for c := 0; c < k; c++ {
			w[n*k+c] = sign(n / 2)
		}
	}
	for _, tc := range []struct {
		name string
		// xSign is the sign row r of the left operand carries.
		xSign func(r int) float32
		run   func(out []float32)
	}{
		{
			name:  "activations x weights",
			xSign: sign,
			run: func(out []float32) {
				l := Linear{Out: cols, In: k, W: w}
				quantizeLinear(&l, kt.weightLevels)
				packed := make([]byte, cols*k)
				corr := make([]int32, cols)
				kt.packB(l.W8, cols, k, kt.actOffset, packed, corr)
				a := make([]byte, rows*k)
				xs := make([]float32, rows)
				kt.quantA(&x[0], k, k, &a[0], &xs[0])
				kt.gemm(&a[0], &packed[0], k, ncb, kt.cols*k, &xs[0], &l.Scale[0], &corr[0], &out[0], cols)
			},
		},
		{
			name:  "probabilities x values",
			xSign: func(int) float32 { return 1 },
			run: func(out []float32) {
				packed := make([]byte, cols*k)
				corr := make([]int32, cols)
				vs := make([]float32, cols)
				kt.quantB(w, cols, k, k, 0, kt.valueLevels, packed, corr, vs, make([]int8, cols*k))
				p := make([]float32, rows*k)
				for i := range p {
					p[i] = 1
				}
				probs := make([]byte, rows*k)
				kt.quantProbs(&p[0], k, k, &probs[0])
				ps := make([]float32, rows)
				for r := range ps {
					ps[r] = 1 / kt.probLevels
				}
				kt.gemmProbs(&probs[0], &packed[0], k, ncb, kt.cols*k, &ps[0], &vs[0], &corr[0], &out[0], cols)
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out := make([]float32, rows*cols)
			tc.run(out)
			// The int32 sum is exact; the float32 epilogue rounds the two
			// scales and two products.
			const tol = 4.0 / (1 << 24)
			for r := 0; r < rows; r++ {
				for n := 0; n < cols; n++ {
					want := float64(k) * float64(tc.xSign(r)*sign(n/2))
					if got := float64(out[r*cols+n]); math.Abs(got-want) > tol*k {
						t.Fatalf("out[%d][%d] = %v, want %v", r, n, got, want)
					}
				}
			}
		})
	}
}

// assertClose checks out against x·wᵀ in float32, relative to the largest
// magnitude of the reference.
func assertClose(t *testing.T, name string, x, w []float32, rows, cols, k int, out []float32, stride int, tol float64) {
	t.Helper()
	var maxRef, maxDiff float64
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			var s float64
			for i := 0; i < k; i++ {
				s += float64(x[r*k+i]) * float64(w[c*k+i])
			}
			maxRef = math.Max(maxRef, math.Abs(s))
			maxDiff = math.Max(maxDiff, math.Abs(s-float64(out[r*stride+c])))
		}
	}
	t.Logf("%s: max|diff| %.3e of max|ref| %.3e", name, maxDiff, maxRef)
	if maxDiff > tol*maxRef {
		t.Fatalf("%s diverges: %.3e > %v × %.3e", name, maxDiff, tol, maxRef)
	}
}
