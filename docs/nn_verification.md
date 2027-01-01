# Neural-network verification (VNN-COMP)

CORA.cpp verifies VNN-COMP instances: an ONNX network, a VNN-LIB property and a timeout. The answer is
`sat` with a counterexample, `unsat`, or `unknown`. The work is tracked in issue #213, phase by phase.
The verifier runs in C++ (`NeuralNetwork::verify`, `include/cora/nn/neural_network/verify.h`); Python
is the front end (ONNX and VNN-LIB into the C++ objects) and the tooling (dev sets, run scripts,
scoring, the scoring-exact counterexample check).

## The verifier

```
NeuralNetwork (dense layers) + NnProperty (intervals, unsafe polytopes A y <= b) + confirm check
        └── NeuralNetwork::verify(property, timeout, NnVerifyOptions, confirm)
                ├── NnProblem: the search net (float32) and the bound net (float64), the intervals
                ├── Attack (by name): pgd, fgsm, center, zonotack
                └── Bounding (by name): zonotope (DeepZ + input splits), conzonotope (CORA's verify)
```

- **Order:** `falsification_order` `attack-first` runs the attack for `attack_time_share` of the
  timeout (at most `attack_first_rounds` rounds), then the branch and bound, then the attack until the
  deadline; `bound-first` skips the first attack.
- **Intervals:** the search runs in `dtype` (not set: float32, on the lean backend, which has no
  float32, float64; a set dtype is taken or refused) inside the float32 interval of each case (the
  smallest float32 at or above `lo`, the largest at or below `hi`); the bounds cover the float64
  interval that also holds `lo` and `hi` rounded to the nearest float32, since the scoring compares
  a float32 input with the bound rounded to float32. So `unsat` covers both rules below; a property
  that only the rounding of `lo` or `hi` violates is `unknown` without a `confirm` callback.
- **Rounding:** a row's bound decides "unsat" only above `verified_margin` (1e-4), a buffer for the
  rounding of the bounds. With large weights or inputs the rounding is larger, so the margin becomes
  at least the rounding error of a row (`priv_rounding_margin`, `result.stats["peak_rounding"]`). A
  safeguard, not a proof: a derivation of the size of the rounding, checked by a random search. The
  proven statement about bounds in floating point needs rounding outward.
  - A sum of `K` products and a bias at values up to `m` is off by at most `8 (K + 2) u (|W| m +
    |b|)`, Higham's bound with `u = 2^-53` for the 8 passes behind one bound. The values are those of
    the relaxation (a ReLU's lower line goes below 0). Beyond the float range the margin is infinite:
    "unknown".
  - The errors reach the rows by `|W|` over all layers. Where that exceeds `verified_margin` it is
    taken tighter, one interval at a time: by the range of the rows' slopes with the weights' signs;
    the same within the bounds of a zonotope; by the slope of one line per neuron, where a neuron
    also counts what its own error may add (estimated from 16 passes with random signs, times 4).
    Where the search optimizes the slopes of the zonotope's lines (`alpha_method` "zonotope",
    `relu_bab_alpha_iterations`), which moves every later bound, only the first of the three.
  - A bound with multipliers of side conditions (`relu-bab`: the splits and the faces of the ReLUs)
    also loses each multiplier times the rounding error of its condition: conditions that contradict
    each other by their rounding alone make the multipliers, and the bound, grow without end.
- **Counterexamples:** every candidate with a loss at most 0 goes through the `confirm` callback, the
  least loss first, at most `max_candidates` per step. From Python it is the scoring's check
  (onnxruntime, then VNN-COMP's checker of the written counterexample, then the robust check of
  [Counterexamples and their check](#counterexamples-and-their-check)), whose rule holds then: a
  float32 point within the bounds rounded to float32. Without a callback (`NeuralNetwork::verify` in
  C++, `network.verify` in Python) `sat` holds for the property as given: the point is moved into
  the interval `[lo, hi]` of each case that it is at most one float32 rounding outside of, the
  float64 network is evaluated at the moved point, and that point and its output are the
  counterexample if the output lies in a polytope of that case. Only a confirmed point is `sat`.
- **Backends:** everything is written on `Tensor`, so the verifier runs on every backend: lean (the
  oracle's arithmetic, float64 only: the oracle tests), eigen (the CPU) and torch (batched, any
  `device`). The gradients are written out (CORA's backprop), not taken from autograd: library code
  does not ask which backend it runs on, and the same code then runs on lean and eigen too.

### Outward rounding

`outward_rounding` `on` counts the rounding of every step against "unsat"; no margin is estimated then.
`auto`, the default, is on for a network on the backend lean alone. The products stay as they are
(rounded to nearest, in any order, with or without fma, on every backend): each step adds a bound `e`
of its rounding to a radius or an offset. Only the bounds that decide have it, in float64; the search's
copies (float32) choose slopes and multipliers, which may be any numbers.

**Status.** The last column names the theorem of CORALean that a row rests on (`outward...` in
`NN/Theorems`, `SumTree...` in `Global/Float`; from the tag `oracle-20261230-d8972b685` on, which is
later than the oracle that the tests run). The theorems are about this model of the code, not about its
tensors:
- a product, sum or quotient `x` is computed with an error of at most `u |x| + t`;
- sums are taken in any order;
- the one addition `abs(f_c) + f_r` of the rescaling does not underflow;
- a product with a multiplier of exactly 0 is 0 (a row that is not finite gives no bound);
- a point `lo = hi`, whose radius is not raised, is its own center (no flush of a subnormal `lo`).

The link from the code to the model is tested, not proven: `test_neural_network_outward_formulas`
compares each bound with its formula in rational arithmetic, and the steps are checked on exact
points.

The certified share of the lines that the VNN-COMP instances run (docs/coverage/benchmarks.md) does not
speak about this code: they run on torch, where `auto` is off. There a verified row has the estimated
margin instead (`priv_verify_rounding.cpp`), whose lines count as open.

The formulas (`priv_outward.h`, `priv_outward_rows.h`) are for networks of ReLUs and products, in the
boundings `zonotope`, `conzonotope` and `zonotope-alpha`. For another activation, `dual_certificate`,
`crown_product_steps` with a product, or a registered bounding, `on` is refused; `auto` stays off, and
the result's `fallbacks` have the reason. The network is the one that is stored: what rewriting or folding a graph
(a residual's bias added to the layer's) rounds when it is read comes before and is not covered.

**The one helper.** `u = 2^-53`, `t = 2^-1022` (the least normal number, so that a kernel may flush
to zero). For a sum of `k` products (a bias counts as one), whose sizes `|W| |x| + |b|` add up to `M`,
computed to nearest as well, and `N` operations behind one entry:

    e(k, M; N) = 2 (k + 4) u M + 4 N t        for (k + 4) u <= 2^-10; NaN counts as +inf

The products are the usual sums of products (no fast, Strassen-like kernel). The exact error is at most
`g (|W| |x| + |b|) + N t` with `g = k u / (1 - k u)`. The factor 2 pays for the rounding of `M`, of `e`
and of adding `e` to a sum, which must be at most `M`: every step keeps this condition. Where
`(k + 4) u <= 2^-10` is not true, or `M` is infinite or no number, `e` is `+inf`. `up(S)` stands for
`S + e(k, S; k)`, the upper bound of a computed sum of `k` nonnegative numbers.

**The set.** `(c, G, dr)` is `{c + G' beta + p : |beta| <= 1, |p| <= dr}` with `r` generators `G_i` and
`m = up(|c| + sum_i |G_i| + dr)`, the largest size of a value in it. After each step the set of the
stored numbers contains the exact image of the set of the stored numbers before it.

| Step | Computed | Bound of the rounding, and where it goes | Theorem |
|---|---|---|---|
| an interval `[lo, hi]` as center and radius | `x = (lo + hi) / 2`, `rad = (hi - lo) / 2` | `rad + e(2, abs(lo) + abs(hi); 3)` | `outwardInterval_holds` |
| linear layer with residuals, `k` terms in all | `W c + b`, `W G_i`, `abs(W) dr` | `e_lin = e(k + r + 4, abs(W) m + abs(b); k (r + 2))`, to `dr` | `outwardLinearLayer_holds` |
| bounds of a layer's input | `l = c - s`, `h = c + s`, `s = sum_i abs(G_i) + dr` | both ends out by `e(r + 3, abs(c) + s; r + 3)` | `outwardUpperEnd_holds` |
| clamps, given bounds, slopes, multipliers, split points | any numbers | none: sound for every value | - |
| line `a z + o +- d` of a ReLU on `[l, h]` | the ends of `relu(z) - a z` at `l`, `0`, `h` | `d + e(8, (1 + abs(a)) max(abs(l), abs(h)); 8)` | `outwardReluLine_holds`; the line above alone (backward pass): `outwardReluUpper_le` |
| line of a product, for each scale `s` of the two | `S^2 / 4`, `-D^2 / 4`, the centers' product | `d + e(2 r + 16, T_1^2 + T_s^2 + abs(c_a c_b); 4 r + 16)`, `T_s = up(s A + B / s)` | `outwardProductLine_holds` |
| line of another activation | the ends of `f(z) - a z` | **open**: the accuracy of the library's `f`, and of the point where the end is taken | - |
| the line applied | `a c + o`, `a G_i`, `abs(a) dr` | `e_act = e(r + 6, abs(a) m + abs(o) + d; 3 r + 6)`, to `dr`; a product: `abs(a) m` is the sum over both operands | `outwardLine_holds` |
| lower bound of a row `A y - b`, `n` outputs | `A c - sum_i abs(A G_i) - abs(A) dr - b` | less `e_out = e(2 n + r + 4, abs(A) m + abs(b); n (r + 2) + 2)` | `outwardOutputRow_le` |

`A` and `B` are the 1-norm radii of the product's two operands. `T_s`, not the resulting interval,
bounds the rounding: `S` or `D` may cancel, and the interval takes the better scale at each end.
`T_s` is rounded up for `r + 10` terms.

**The backward pass** (CROWN, its slopes, crown-bab's nodes with their multipliers). `L_k` are the rows'
coefficients of layer `k`'s output, any numbers; `m_x`, `m_z` bound the sizes of the layer's input and
of the activation's input on the set.

| Step | Computed | Taken from the constant | Theorem |
|---|---|---|---|
| lines `a_l, o_l` below, `a_h, o_h` above; a split's multiplier | `L+ a_l + L- a_h (+ s max(b, 0))`, `L+ o_l + L- o_h` | `up(abs(L) e(n + 6, a m_z + o; 4) + abs(b) e(n + 6, m_z; 4)) + 4 (n + 4) t (n + sum(m_z))`, with a multiplier `+ 4 t (n + sum(m_z))`; `a, o` are the larger sizes of the two lines | `outwardBackwardActivation_le` |
| linear layer, `n` outputs | `L W`, `L b` | `up(abs(L) e(n + 4, abs(W) m_x + abs(b); n)) + 4 n^2 t + 4 n t sum(m_x)`, `n` plus the number of layers (an output that several layers read) | `outwardBackwardLinear_le` |
| the input interval, `n0` inputs, and the sum of the constants `C_i` | `L_0 x - abs(L_0) rad + C` | `e(2 n0 + j + 4, abs(L_0) (abs(x) + rad) + sum abs(C_i); 2 n0 + j)` | `SumTree.sum_add_le_raised` |

`j` counts the constants and the additions of the shares above (one per share, one per output that it
reads). The sum of all shares is rounded up once more, for `n0 + j + 8` terms and the most entries of
a share's sum.

A product layer `[a; b] -> [a o b; 0]`: a row's `a m_z` is the sum over both operands, and the layer that
reads its output has `m_x = up(m_a m_b)`, which may be larger than `m_z`.

The terms with `t` alone: a product that is flushed to zero loses up to `t`, however small `L` is. Linear
layer: `n` products in an entry of `L W`, times `m_x`, and the `n` products of `L b`. Lines: at most 3
products of a neuron in the coefficient, times `m_z`, and as many in the constant. The products with
`e` are in the same terms. The chord's offset has the `e` of a ReLU's line.

A pass on converted records or on windows takes the same vectors, converted or gathered.

**The constraints** (`zonotack`): rows `C beta <= d` over `|beta| <= 1`. An error of `C` moves a row by
at most the sum of its entries' errors, so everything goes to `d`.

| Step | Computed | Added to `d` | Theorem |
|---|---|---|---|
| the unsafe set `A y <= b` | `C = A G`, `d = b - A c + abs(A) dr + margin` | `e_out + e(3, abs(margin) + abs(d); 3)` | `outwardMarginRow_holds` |
| a split `z <= p`, `z >= p`, not remembered | `+-G beta <= +-(p - c)` | none, provided that the split changes no line of a ReLU: then both children have the same set and take the same number, so they cover every `beta` | - |
| a split that is remembered | the same `+ dr` | `e(3, abs(p - c) + dr; 3)`, added to `dr`; two pieces are cut at `p = 0` or `p = c`, where `p - c` is exact; `dr` is above 0 here, so the row is always raised (`remember_point_splits_only` has no point center left) | `outwardRememberedSplit_le` |
| the rows `relu(z) >= 0`, `relu(z) >= z` | from `c, G, dr` before and after | `e(2 q + 6, sizes of the centers and radii + 1-norms of both rows; 2 q + 6)` | `outwardRow_holds` |
| a factor's bound, `q` factors in `[-1, 1]` | `(d - sum_(k != j) min(C_k beta_k)) / C_j` | `e(q + 8, abs(d) + abs(C)_1; 4 q + 8)` to `d` once, before the passes: it covers the sums and the quotients of every pass | `outwardFactorBound_holds`, for `fourier_motzkin_order` `cora` |
| the box as center and radius | `f_c`, `f_r` as an interval above | as above, `f_r` at most 1 | `outwardInterval_holds` |
| the rows on the new factors | `d - C f_c`, `C f_r`, the error factors' share into `d` | `e(2 q + 4, abs(d) + abs(C) (abs(f_c) + f_r); 3 q + 2)` | `outwardRow_holds` |
| the input set on them | `x + G f_c`, `G f_r` | `e(q0 + 4, abs(x) + abs(G) (abs(f_c) + f_r) + dr; 2 q0 + 2)`, to the input's `dr`; none for an input without a generator | `outwardRescaled_holds` |
| `naive`: an interval in `k` pieces | centers `x - rad + w (2 p + 1)`, `w = rad / k` | `w + e(6, abs(x) + 2 rad; k + 6)`, none for a point; the center has the error of `w` up to `2 k - 1` times | `outwardPieces_cover` |

A child is empty only if some `f_l > f_h` after these steps, or a held side is out of reach:
`c + dr + sum_i abs(G_i) + e(r + 3, ...) < 0`. A bound that is not finite is no bound; it never makes a
child empty.

**The multipliers** (relu-bab, and its test for empty nodes): `L(v) = -|w + v C|_1 - v d` for any
`v >= 0`, over `j` rows and `q` factors.

| Step | Computed | Bound of the rounding | Theorem |
|---|---|---|---|
| a row from a neuron's input and output rows | `C = a G_in + g G_out`, `d` from the centers, radii and the chord | in the sum below, by its size `s = (1 + slope) (abs(G_in)_1 + abs(c) + dr + max(abs(l), abs(h))) + abs(G_out)_1 + abs(c_out) + dr_out` | `outwardMultiplierRow_holds`, `outwardMultiplierSize_ge` |
| the chord above, any slope `>= 0` | offset `max(-slope l, h - slope h)` | in `s` | `outwardChordOffset_le` |
| `base + L(v)`, `j` multipliers | the sums | less `up(e(2 q + 3 j + 24, abs(base) + abs(w)_1 + v s; (q + 1) (3 j + 4)) + 4 (3 q + 16) t sum(v))`; `base` and `w` are a row of the output, which loses its `e_out` | `outwardMultipliers_le`; `base` and `w`: `outwardRow_holds`; without rows `SumTree.sum_le_raised`, negated |

**affine-bab.** A neuron's input is `z = A e + c +- w` for the factors `e`. Its center is the value of
the backward pass, which has lost `E` (the table above), plus `abs(A)_1`: so
`w = up(2 E + w')`, `w' = e(n + 6, abs(value) + 2 abs(A)_1; 2 n)`. The row needs its lower side alone,
where the pass's loss counts already: `w_0 = up(w' + e(2, abs(center) + abs(b); 2))`. The split
neuron's own factor is replaced by its form of `z`, `ratio` its coefficient. The theorems of this
paragraph are `outwardAffineForm_holds` (`w`), `outwardAffineRowDistance_holds` (`w_0`),
`outwardSubstitution_holds` (the replaced factor) and `outwardAffineRoot_le` (the root without splits).

Two assumptions go beyond the model above and are not checked by the code:
- gradual underflow: sums and differences that are multiplied afterwards (`p - q`, `l - c`, `c - h`,
  `abs(ratio) + p + q`, `abs(c) + w`, the 1-norms) have a relative error only. IEEE arithmetic does
  this; a kernel that flushes to zero is not covered here. The product of a ratio is the exception in
  the code: `4 t sum(abs(A)_1 + w)` pays for its flush, but the theorem is stated without it.
- the sizes: `16 (n + 3 D + 1) (D + 1) u <= 1` (`n D` up to `5e14`) and `t (abs(c) + abs(A)_1 + w) <= u`
  (sizes below `1e291`).

| Step | Computed | Bound of the rounding | Theorem |
|---|---|---|---|
| half the chord's offset `h` | `o_h / 2`, `o_h` with the line's `e` added | none: with the line's `e` added `o_h` is at least `4 t`, so the half is exact | `outwardReluHalf_holds` (only with that `e`) |
| a node's value at multipliers `p, q >= 0`, depth `D` | `c_0 + p b_0 + q b_1 - abs(r)_1` | less `up((p + q + abs(ratio)) w + w_0 + 4 t sum(abs(A)_1 + w) + e(2 (n + D + 16), M; (n + 4) (D + 1)))`; `M` the sizes of all terms, also `(p + q + abs(ratio)) (abs(c) + abs(A)_1 + w)`, as the ratio is a quotient itself; `4 t` for a ratio that is flushed to zero | `outwardAffineNode_le` |
| an empty side | `b > a_1` | only if `b > up(a_1 + w + e(n + 3, abs(c) + abs(l) + abs(h); 3))`, no absolute slack | `outwardEmptySide` |

**Not in the table yet:** the softmax's upper line (`crown_softmax_lse`), a product's planes
(`crown_product_steps`), the image that a layer reads of its source's interval, and the smooth
activations. Until they have a row, `on` refuses a network or an option that needs them.

## The front end (Python)

```
onnx file ──> cora.nn.onnx_network.OnnxNetwork ──> layers() ──> cora.nn.NeuralNetwork (eigen or torch)
vnnlib file ─> cora.nn.vnnlib.Property: cases = input interval + union of polytopes {y : A y <= b}
                    └── cora.nn.verify.load ──> verify(instance, timeout, cora.nn.vnncomp_options(...))
                              └── NeuralNetwork.verify (C++), confirm = the scoring's check
```

- **Network.** `OnnxNetwork` runs the graph node by node on torch (one sample of the declared shape
  at a time, the rows by `torch.func.vmap`), so ONNX shapes keep their meaning. A graph that is a
  chain of affine parts and relu/sigmoid/tanh lowers to dense layers: the layer's matrix is the image
  of the unit vectors with the additive constants dropped (a Gemm keeps its weights bit for bit), its
  bias the image of zero. A graph with a Conv, ConvTranspose or AveragePool lowers layer by layer
  instead, and no convolution becomes a matrix: Conv is a C++ `Conv2d` (groups, strides,
  dilations, asymmetric pads; Conv1D as width 1), ConvTranspose its transpose
  (`ConvTranspose2d`), BatchNormalization and AveragePool depthwise convolutions, the data
  moves (Transpose, Pad, Slice, Gather, Concat with constants, nearest Upsample) a `Gather`
  found by running the node on the indices, Flatten and Reshape nothing, Gemm and MatMul dense
  layers, and an added constant the bias of the layer before (a BatchNormalization after a Conv or a
  Gemm folds into it, one of features elsewhere is a diagonal dense layer). A Slice or Gather of a
  value of the input is such a data move, not shape arithmetic (linearizenn slices its input).
  Two branches joined by an Add (a ResNet, soundnessbench's carriers) become a graph: each value is
  a pending sum of maps of earlier outputs, emitted as layers when an activation or the output
  needs it, the longest term as a chain and the others as residuals of its last layer (`source`,
  `residuals` of a `Layer`). A Concat of branches is their sum, each term padded into its place by
  a gather (linearizenn's controller beside its linear part). A MaxPool without pads lowers to `max(a, b) = b + relu(a - b)` pairwise
  over its window (a grouped convolution of the differences, a ReLU, a gather plus a residual
  convolution of the second items, per round). What does not lower, or what C++ refuses, goes to
  the attack on the ONNX model below (`unknown` at once only if the property does not read).
- **The 2026 graphs (smart_turn, cctsdb_yolo, collins_aerospace, mscn_2048d_dual).** A graph of
  several inputs takes them joined, flat, in the graph's order (as VNN-LIB 2.0 declares them and
  the scoring feeds them): each input is a Slice of the joined one, reshaped; the property's
  interval is the product of the inputs' intervals, the counterexample gives each input its own
  block. A Slice or Gather of an input without a batch axis (cctsdb's image and patch in one vector)
  is a gather. LeakyRelu of slope `a` in [0, 1] is `relu((1 - a) x) + a x` exactly: a ReLU layer of
  the scaled value and a residual, so every bounding, relaxation and split of the ReLU bounds it, as
  tight as its own chord and lines. A padded MaxPool (YOLOv5's SPPF; no dilation, pads below the
  kernel) pads by copies of the edge, a gather, whose windows keep their maximum; Resize (nearest,
  asymmetric, floor, integer scales) is a gather. QuantizeLinear, DequantizeLinear, Erf and Sqrt run
  (smart_turn's quantized network), but do not lower. A MatMul of the rows `(1, K, d)` of a value by
  `B (d, m)` whose matrix (K copies of B on its diagonal) exceeds 2^23 entries is a 1 x 1
  convolution of the rows (mscn_2048d's sets: 12288 squared, 1.2 GB, before), and the groups of a
  folded property whose layers exceed 2 GiB are built one at a time as they are verified. A file of
  text in place of the model (a saved download log) is "not an ONNX model (looks like text)".
- **Networks C++ refuses: the attack on the ONNX model (`cora.nn.onnx_attack`).** A network that
  does not lower or build (smart_turn's int8 QuantizeLinear chain, cctsdb_yolo's Cast of the patch
  position) is still attacked, its property read: every candidate runs through onnxruntime, the
  scoring's replay, and only a point that the confirm callback takes (the scoring's check, the
  robust check) is `sat`. The interval's center first, then signed steps of half the interval's
  width, shrinking by 0.7 to 1/100, 12 per start, from the center and then from random points; the
  gradient that of the float surrogate (`OnnxNetwork.float_surrogate`: a QuantizeLinear as `x /
  scale + zero`, no round and no clip; the quantized network's gradient is 0 almost everywhere), a
  random corner where the surrogate has none. smart_turn's output is constant on random points of
  its interval (0.918 on dev instance 0); the first step from the center reaches the unsafe 0.5.
- **int8 networks on AVX2 (`cora.nn.quantized_replay`).** The scorer's CPU (an AMD EPYC: AVX2,
  no VNNI) computes an int8 network differently. onnxruntime with all optimizations fuses the
  QDQ chains into QLinearConv, QLinearMatMul and QGemm (uint8 activations, int8 weights); MLAS
  multiplies them by `vpmaddubsw`, which sums the products of each pair `k = 2p, 2p + 1` along K
  into int16 with saturation (a convolution's K: kernel position, then input channel), where
  VNNI's `vpdpbusd` (this host) is exact. A pair of weights of one sign with `|b0| + |b1| > 128`
  can saturate (`255 * 129 > 32767`). On smart_turn, 98% of the audio encoder's outputs move (up
  to 139 quantization steps): our witnesses gave 0.918 here and 0.5 on the scorer.
  `Avx2Replay` runs the graph onnxruntime optimizes, each fused product apart: its exact int32
  accumulator by onnxruntime's MatMulInteger (of the im2col rows of a convolution, padded with
  the zero point), plus the loss of every saturated pair, requantized as MLAS (float32 scale
  `a_scale b_scale / y_scale`, clipped, rounded half to even); the other nodes run in
  onnxruntime between them. It reproduces the official AVX2 outputs of all 100 smart_turn
  witnesses of alpha-beta-CROWN and vibecheck exactly (0.5141774 to 0.9176483), and 0.5 for
  ours; about 1.6 s per replay here. A probe checks that this CPU's products are exact (else its
  onnxruntime is the AVX2 one already). The robust check replays an int8 graph there too (a
  margin of at least `ROBUST_TAU s_i`), and the ONNX attack takes a candidate only if it lies in
  the unsafe set there; its gradient is that of the sum of the losses in the float surrogate and
  in its copy that saturates as AVX2 (`Avx2Replay.surrogate`, `OnnxNetwork.adjust`; products of
  more than 2^23 pair evaluations, smart_turn's video convolutions, keep the exact sum). A graph
  without quantized operations is unchanged.
- **Integer cells (`IntegerCells`, cctsdb_yolo).** A case whose free inputs are each read only by
  a Gather of that one element whose value only Casts to an integer read (the patch position:
  `int64(x)` places the patch) is a finite set of cells, the integers `trunc(lo)` to `trunc(hi)`
  per input (the bounds' float32 roundings too), on each of which every cast value is constant;
  all their combinations up to 65536 (cctsdb's dev intervals: 408 to 1596). Each cell's point (the
  integer plus a half, clipped to the interval) runs through onnxruntime first. If none is a
  counterexample, the cells are proven one by one by the interval enclosure of the graph
  (`cora.nn.onnx_intervals`), on two intervals per cell: the interval in the reals and the float32
  interval, each free input cut to the values that truncate to the cell's integer (a fixed input is
  then a point; their hull, one float32 step wide, widens through YOLO's 30 convolutions until its
  ArgMax no longer decides). `unsat` if every cell's enclosure misses the unsafe set (each polytope
  has a row whose rounded-down least value is above 0), else `unknown`; the cells on the instance's
  threads.
- **Interval enclosures (`cora.nn.onnx_intervals`).** The graph runs node by node on float64
  intervals that enclose its value in real arithmetic (the constants as the file gives them, the
  network loaded in float64). Data moves, selections and monotone operations without arithmetic
  (Reshape, Slice, Gather, Concat, ScatterND, Where, Relu, Max, Min, Clip, MaxPool, nearest
  Resize, Pad) run on both ends, exactly; Add, Sub, Mul, Div, Sqrt are interval arithmetic, each
  end one float64 step outward; ReduceSum and ReduceMean move the ends' sums out by `gamma_(n+1)`
  of the terms' magnitudes; Conv, MatMul and Gemm of constant weights take the center `c` and
  radius `r`, `W c + b` with `gamma_(K+2) (|W| |c| + |b|) + |W| r` (one map of `|W|`, its own
  rounding covered by the factor `1 + 8 gamma`), `gamma_k = k u / (1 - k u)` the bound of a sum of
  `k` products in any order (Higham). Integer and Boolean values must come out exact: a Cast to an
  integer if both ends truncate alike, an ArgMax if its first largest lower end is above every
  earlier entry's upper end and at least every later one's, an Equal if both sides are one point
  or disjoint; else `Undecided`, and the cell is not proven. On a point of cctsdb's patch-1 the
  enclosure of the IoU is 9e-4 wide (1e-8 after the first convolutions); 65 ms per interval.
- **Large VNN-LIB 2.0 files.** The reference parser takes 60 s for smart_turn's 1268224 interval
  lines (121 MB): `parse_with_boxes` reads each line `(assert (and (>= X[i] a) (<= X[i] b)))` of
  one declared input (either bound first) apart, by a regex, and the rest by the parser; an interval
  line is a conjunct of every case, as the parser makes it (the same cases bit for bit on every
  dev benchmark's first 2.0 file), and a line of an undeclared input or of the wrong index count
  sends the whole text to the parser. The scoring's 2.0 check (`check_counterexample`) reads the
  same way, once per text, and checks the interval lines at once, each in the variable's dtype
  against the bound less the tolerance (as `_eval_bool` and NumPy 2 compare). 6 s for smart_turn.
- **Products (Phase 4).** A product of two values (lsnc_relu's Lyapunov terms `x P x`) lowers to
  a layer of `Activation::product`: a dense map to `[a; b]`, the product `[a o b; 0]`, a dense map
  that takes the first half (at most 4096 entries). A difference of branches takes `-I`, a
  constant minus a value and a scaling by constants (Mul, Div, Neg, Cast) fold into the map before
  or become a diagonal layer, and ReduceSum is a dense layer of ones. A graph without a
  convolution that is no chain (a product, a join) lowers the same way. verify encloses the
  product on the zonotope itself, not on the bounds (`priv_product_line`): with `a = c_a + x`,
  `b = c_b + y`, `x = G_a beta`, `y = G_b beta` (the interval center's radii as factors of their
  own), `a b = c_a c_b + c_b x + c_a y + x y`, the linear part exact (slopes `[c_b; c_a]`) and the
  rest `x y = ((lambda x + y / lambda)^2 - (lambda x - y / lambda)^2) / 4` in
  `[-D^2 / 4, S^2 / 4]` with `S, D = |lambda G_a +- G_b / lambda|_1`, intersected over `lambda = 1`
  (the squares of `(a +- b) / 2`, exact for `a = b`) and `lambda = sqrt(|G_b|_1 / |G_a|_1)` (at
  most `|G_a|_1 |G_b|_1`, the bilinear bound), widened by the rounding. When one factor varies far
  less than the other (a softmax's weights times the values, `x` times a constant-like `P x`) the
  rest is that much smaller than the squares': on lsnc_relu's first interval the products' errors
  drop from 17 and 82 to 6.1 and 5.2. The interval gradient takes `a_m b_m +- (|a_m| r_b + |b_m| r_a
  + r_a r_b)`, the backward bound the line's two parallels through the transposed slopes, the
  gradients `[b; a]`; the set operations outside verify refuse the layer. `Activation::square`
  (slope `l + u`, radius `(u - l)^2 / 8` widened by the rounding) stays for `x^2`. A negative slope
  (x^2 left of 0, the reciprocal) maps the interval center's radius by its absolute value.
- **Sign (Phase 4, traffic_signs).** `Activation::sign` (CORA.cpp only): on `[l, u]` the line of
  slope 0 between `sign(l)` and `sign(u)` (exact: the values are halves), the interval `[sign(l),
  sign(u)]`, the derivative 0 in the bounds' heuristics; the attack's gradient takes the
  straight-through estimator (1 on `[-1, 1]`), so that PGD moves on a binarized network. The
  weights' Sign folds as a constant. A Softmax that makes the output is dropped when the property
  only compares outputs (`y_i - y_j <= 0`: it keeps their order); with any other property the
  Softmax stays, lowered as below. traffic_signs' three networks lower and give onnxruntime's
  probabilities to 7e-8.
- **Softmax and attention (Phase 4, cGAN's transformer).** A Softmax inside the network lowers to
  `1 / sum_t exp(x_t - x_q)`: the differences by two gathers of the same layer (one with the
  factor -1), a layer of `Activation::exp`, their sums by a 1 x 1 convolution, then a layer of
  `Activation::reciprocal`, `1 / max(x, 1)`, which is `1 / x` there because the term `t = q` is
  exactly 1. A MatMul of two values (`theta^T phi`, `g attn^T`) is a sum of products: two gathers
  into one product layer `[a; b]`, then a 1 x 1 convolution of ones over the first half; nothing
  is dense. A reciprocal layer that reads an exp layer alone (the sums of a softmax) also bounds
  its input by the image of the exps' interval `[e^l, e^u]` (at least 1, as the term `t = q` is), so
  the reciprocal's chord spans the sums' true range, not the zonotope's. The lines (CORA.cpp only):
  exp takes the chord's slope `m`, the range of `exp(x) - m x` at the ends and at `log m`; the
  reciprocal the chord's slope on `[max(l, 1), max(u, 1)]`, the range of `f(x) - m x` at `l`, `u`, 1
  and `sqrt(l u)`; both widened by 16 ulps of the largest term. A bound beyond the float range (an
  exp that overflows) has no line: that batch stays open (`out_of_range_sets`), the instance is
  never unsat for it, and the attack goes on. cGAN's `small_transformer` lowers to 90 layers and
  gives onnxruntime's output to 4e-7.
- **Vision transformers (Phase 4, vit_2023).** The graph builds its class token from the batch
  size (Shape, Gather, Unsqueeze, Concat, ConstantOfShape), which folds as shape arithmetic; the
  token joins the patches as a Concat with a constant. Slice takes its bounds from the attributes
  before opset 10. A BatchNormalization of a token sequence `(C, L)` is a gather with factors, and
  ReduceMean (the mean over the tokens) a dense layer of `1 / count`. Both networks lower (71 and
  100 layers) and give onnxruntime's output to 4e-7. With the 1 GiB batch budget the slot budget
  keeps 768 of the 3072 input generators and boxes the rest, and an exp's bound then overflows; an
  8 GiB budget keeps them all (2.6 GiB peak) and finishes a first iteration, but the margin's
  lower bound stays below -20 where the network's linearization varies by 0.33 over the interval:
  the products and the softmax's lines are far too loose to verify yet. Measured on a 40 GB A100:
  the slot estimate is conservative (16 GiB kept 1536 input generators of ibp's 3072 and an interval
  of radius 28 on the output; the zonotope's root margin -5.7, CROWN's -0.18), so the vit preset's
  `memory_budget` is 32 GiB: all generators, 13 slots, ibp's root margins -0.03 to -0.06 (CROWN) and
  pgd's some roots verified at once. The ReLU-slope steps (`alpha_iterations`) left the root bound
  unchanged (the softmax and the products are the loose part), so the preset turns them off. The
  preset only changes the budgets, not an enclosure.
- **The softmax's upper line (`crown_softmax_lse`, CORA.cpp only; the vit preset).** CROWN's
  passes (`priv_backward_lower`: the check's backward bound, CROWN's layer bounds, relu-bab's
  root) bound a softmax's `p_i = 1 / s_i`, `s_i = sum_t A_it exp(d_t) + b_i`, from above by the
  log-sum-exp bound of Wei et al. (AISTATS 2023) on the exps' inputs `d` instead of the
  reciprocal's chord over the exps' tangents (on random 17-term softmaxes half the gap). The layer
  (`ZonoNet::softmax`) is a reciprocal whose sums read only the exp layer before it, with
  nonnegative weights `A` and bias `b` and no residual (`Layer::nonnegative`). A row below 0 at
  neuron `i` takes `p_i <= a'_i + c_i y_i - c_i sum_t w_it (d_t - d0_t)` with `y_i = -log s_i(d0)`,
  where its sums' bounds `[l, u]` (`l > 0`) give `y = -log s in [-log u, -log l]`, `c_i >= 0` the
  chord's slope of `exp` there and `a'_i` the larger of `1 / u - c y_lo`, `1 / l - c y_hi`, and
  `d0 = (l_d + u_d) / 2` is the middle of the exps' input bounds, `w_it = A_it exp(d0_t) / s_i(d0)`.
  The rows above 0 keep the reciprocal's tangent below and the exps' chords (the same family as Wei
  et al.'s lower bound). **Soundness:** `p = 1 / max(s, 1) <= 1 / s = exp(y)` for `s > 0`; `exp`
  is convex, so a line at or above it at both ends of `[y_lo, y_hi]` is above it between them;
  `log s(d)` is convex in `d` (a log-sum-exp of `d_t + log A_it` and `log b_i`, `A, b >= 0`), so
  `y <= y(d0) - grad log s(d0) (d - d0)` for every `d`, and `c >= 0` keeps the direction. Both hold
  for the true `d` and `s` since `[l_d, u_d]` and `[l, u]` do. Rounding: the offset is widened by
  16 ulps of `1 / l + c (|y_lo| + |y_hi|)` and by `4 (n + 4)` ulps (n the sums' inputs) of
  `c (|log s0| + |w d0| + sum_t w_t (u_d - l_d) / 2 + 1)`, an allowance for the sums, the log and
  the computed weights' error times `|d - d0|`. CORALean's `softmaxUpperLine_holds` proves the line
  in directed rounding for an allowance of any size `>= 0`; that this size covers the rounding to
  nearest is not proven. A neuron whose bounds or values are not finite, or `l <= 0`, keeps the two
  layers' lines. The slope steps' reverse pass evaluates the same line at the exps' inputs, so their
  gradient stays the bound's.
- **Native convolutions (`native_conv`, CORA.cpp only; the cifar100, tinyimagenet and
  challenging_certified_training presets).** A convolution layer maps rows by its patches: a
  gather of each output pixel's patch and a product with the kernel as a matrix (`conv2d.cpp`; the
  transpose folds the patches back), nine times the layer's entries for a 3 x 3 kernel. With
  `native_conv` the float32 networks map by the tensor operations `conv2d` and `conv_transpose2d`
  instead (`Layer::native_convolution`; `docs/tensor.md`: torch's convolutions, cuDNN's on CUDA;
  the portable default is the patches' product again): the attack's network and the search copy
  of crown-bab's steps (`crown_bab_search`). The float64 network of the bounds keeps its patches:
  every deciding bound is the patches' product bit for bit, so `priv_backward_lower`'s default
  call is unchanged, and cuDNN's float64 convolutions are no faster than the patches' product
  (its transposed one is slower). In float32 the native operation takes about an eighth of the
  patches' time and holds no patches, so a batch of the steps is larger (twice from the dtype,
  the rest from the patches; `Layer::work` counts a native layer as 4 layers, cuDNN's measured
  workspace); the float64 pass then runs in chunks of the batch its own bytes allow
  (`crown_bab_exact_seconds`, under a tenth of the search). Measured (dev seed 1001, A100,
  crown-bab's nodes per second): challenging_certified_training's cnn7 63 to 209 and wide cnn7
  41 to 86, tinyimagenet 80 to above 200. **Soundness and
  rounding:** the search copy's steps only choose slopes and multipliers, which any values make
  sound, and the attack's points are checked on the float64 network. A native layer's products of
  radii (`abs_rows`: |W| r) still gain a slack of `(4 n + 256)` ulps of the largest radius times
  the kernel's largest absolute row sum (`n` the terms of a sum), so they are not below the exact
  product for a sum in any order (`native` test: at least the patches' product, within 1e-10).
- **CROWN's windows (`relu_bab_crown_windows`, CORA.cpp only; the challenging_certified_training
  preset).** In a chain of convolutions with ReLUs between them, the input `z` of a neuron of
  layer k reads only the pixels of its receptive field. `priv_crown_bounds` then bounds the
  crossing neurons of such a layer on *windows*: per pixel of layer k (and at most 32 of its
  channels, an entry) the layers 0..k restricted to the pixels the entry reads
  (`priv_conv_windows`: the same kernel on each entry's own pixel lists, a pixel outside the
  image or the window reads 0; `priv_gather_windows` picks the entry's channels), with each
  entry's own copies of the biases, the earlier layers' bounds, the start slopes and the interval
  (`aux_window_bounds`). The entries are the batch axis of the same `priv_backward_lower` (and of
  the same slope steps), so one pass bounds hundreds of pixels on a few thousand entries of
  Lambda each instead of the whole layers' (cifar10 wide_cnn7: 19 000 against 330 000 for its
  fourth convolution). **Soundness:** the windows' net computes exactly `z_k` at the entry's
  neurons from the windowed inputs (a convolution's output pixel is a sum over its patch; a patch
  entry outside the image is the padding's 0, and every in-image pixel the outputs read is in the
  window by construction, `conv_reads`), each of its neurons is a neuron of the network with that
  neuron's bounds, and a padding slot's Lambda is 0 (no patch entry points to it). The pass is the
  network's pass with the zero entries of Lambda left out: the bounds agree with the whole
  layers' to rounding (`crown_windows` test: 1e-9, with and without slope steps). Out of memory:
  half the entries, at one entry the whole layers. Measured (dev seed 1001, 20 slope steps): the
  root's layer bounds 111 s -> 44 s (wide_cnn7, 30 109 crossing neurons) and 56 s -> 16 s (cnn7);
  with 5 steps 13 s and 4.5 s at the same crossing counts.
- **The lean root check (`lean_root_check`, CORA.cpp only; the vggnet16 preset).** Before the
  branch and bound, each interval is propagated once as an unrecorded zonotope (`aux_lean_root`)
  with a generator per moved input (`r_i > 0`) and, per activation layer, a slot for exactly the
  neurons whose line has an error (`ZonoNet::dynamic_slot_bytes`: as many as the generators' bytes
  allow, the rest of the errors in the interval center); the generators go through a convolution 16
  at a time. The interval is decided when the zonotope's margins exclude every polytope of its case;
  else, or out of memory or late, the usual search follows. vggnet16_2022 moves 1 to 100 of 150 528
  inputs by 1e-5 to 1e-3: the batch's recorded set held 1 to 18 input generators within its memory
  and no slot, so the other moved inputs and every error went through interval arithmetic (root
  margin -4e15); the lean zonotope has 2 to 104 factors and decides the four dev instances in 0.1 to
  0.7 s (15 GiB peak, 14 of them the attack's). With `root_check_first` it runs before the attack.
  **Soundness:** the zonotope is `ZonoNet::forward`'s: which neurons get a slot is free (an error
  without a slot is added to the interval center's radius, never dropped), and the input's
  generators are exactly its moved dimensions, the others a point. CORALean proves the check
  (`GraphNet.rootSafe_sound`).
- **A product's planes (`crown_product_steps`, CORA.cpp only; the vit preset).** A product layer
  `y = a b` is bounded by the line on its recorded input set (`priv_product_line`). With
  `ZonoBackward::product_mix` and `product_side` a row reads instead, per product neuron, the plane
  `(1 - g) Z + g (t P1 + (1 - t) P2)`: `Z` the set's line (below or above, by the sign of the row's
  Lambda), `P1`, `P2` McCormick's two planes at the operands' bounds `[l_a, u_a]`, `[l_b, u_b]`
  (below: `l_b a + l_a b - l_a l_b`, `u_b a + u_a b - u_a u_b`; above: `u_b a + l_a b - l_a u_b`,
  `l_b a + u_a b - u_a l_b`), `g` (mix) and `t` (side) in `[0, 1]` per row. crown-bab steps them
  at the root together with the lower slopes (`crown_product_steps` projected Adam steps of
  `crown_product_step` from `crown_product_start`, 1: McCormick's planes; each row keeps the
  planes of its best bound) and every node's pass reads them. With them CROWN's layer bounds
  also bound each product layer's operands (one of its copies, `priv_same_forms`: operands for which
  the linear layers above pick, by gathers, entries of a layer with exactly equal stored rows and
  biases; the copies take its bounds as they are, CORALean's `CrownNet.sameForm_traces`) and step the
  earlier products' planes per row (`relu_bab_crown_iterations`; `relu_bab_crown_time_share`
  of the time left for the steps, then plain passes). **Soundness:** McCormick's planes hold on
  the operands' interval (`(a - l_a)(b - l_b) >= 0` and the three like it), the set's line on the
  true operands, which lie in both; a convex combination of valid lower (upper) planes is one. Each
  step's bound holds for any `g`, `t` in `[0, 1]` (clamped in the pass); where a bound is not finite
  the set's line alone is read. Rounding: the mixed plane's offset moves outward by 16 ulps of the
  planes' sizes times `g`. Measured (vit_2023, dev seed 1001, pgd model): the root's weakest row
  -0.61 -> -0.21 (alpha,beta-CROWN's alpha-CROWN: -0.21); from the set's line (start
  0) the steps stay at -0.52, so they start at McCormick's planes.
- **nn4sys (Phase 4).** A Gather's negative index counts from the end (pensieve's last entry of a
  row, index -1). lindex and the three pensieve_simple networks lower and give onnxruntime's
  output to 6e-7. pensieve_parallel's input `[12, 8]` has no batch axis: only a Reshape to a batch
  of 1 may read it. Its `x^3 / sum x^3` lowers as `Activation::cube` (Pow(x, 3)), the sum to
  `Activation::inverse` (`1 / x`, verify only for `x > 0`: a bound `l <= 0` is out of range, and that
  batch stays open), and a product layer of the cubes and the broadcast inverse. The lines (CORA.cpp
  only): x^3 the chord's slope `l^2 + l u + u^2` with the range of `x^3 - m x` at the ends and at
  `+-sqrt(m / 3)`, `1 / x` the chord's slope `-1 / (l u)` with the convex `1 / x - m x` least at
  `sqrt(l u)`, both widened by the rounding. A cube or an inverse layer that reads a ReLU, cube or
  exp layer alone also bounds its input by the image of that layer's interval, so the sums of cubes
  of ReLUs stay at least the cubes of the ReLUs' lower bounds. Both pensieve_parallel networks lower
  and equal the float64 graph to 1e-13 (onnxruntime's float32 to 3e-5). lindex's properties have
  thousands of cases, each a small interval with its own two polytopes. The attack's loss and
  gradient take each row's margins over its own case's polytopes only (`NnProblem` per case, when
  the most polytopes of a case times the outputs is below all of them), the batch budget counts the
  rows of the polytopes, and the branch and bound goes chunk by chunk of cases of at most 256 rows
  (`NnProblem::subproblem`; unsat when every chunk is). lindex_60000 took 44 GiB and ran past its
  deadline; now 1.2 GiB within it, and lindex_10000 is unsat in 17 s with `conzonotope` bounding.
- **Fixed inputs (nn4sys' mscn).** mscn multiplies each set's features by a mask of the input and
  divides their sum by the mask's sum: a product of two values. A property that fixes the masks
  (`lo = hi`) makes both linear: `fold_fixed_inputs` makes every value that reads only fixed inputs
  a constant (computed at the interval's center in float64), and the folded graph equals the network
  on every point of the interval. When all cases fix an input to one value, one network takes them
  all. mscn's cases fix the masks to other values in other cases, so the loader groups the cases by
  their values of the inputs that the products need fixed (`product_inputs`: a Div's divisor, the
  factor of a Mul or MatMul that reads fewer inputs; mscn's 11 or 22 mask entries) and folds each
  group apart, at most 32 groups (`MAX_FOLD_GROUPS`; mscn has 10 to 12). Each folded network equals
  the network on the intervals of its group's cases (each input it takes as a constant has that
  value in every case of the group), so the property holds iff it holds for each group on its
  network: verify runs the groups one after the other, fewest cases first, each an equal share of
  the time left (what an easy group leaves goes to the larger ones), sat as soon as one is (the
  counterexample is a point of the original input, checked on the original graph), unsat only if
  every group is. Each case leaves one to three of the 308 inputs free, so a property folded in
  groups gives input generators to at most as many inputs as a case leaves free (`num_init_gens`; a
  fixed input's generator is zero, and the heuristic ranks it last), 10 error slots per layer and
  batches of up to 4096 intervals (`FOLDED_PARTS`): each interval is cheap, and there are many.
  pensieve_big, not folded, goes unknown at 59 s with either the cap or the 10 slots. With
  `fold_one_group` (nn4sys' preset), a property that folds in one group (all cases fix the masks
  alike, mscn_2048d_dual's cardinality_1_1) is a folded property of one part as well. mscn's outputs
  come within 4e-5 of the property's bounds (cardinality_0_3800: 0.67690 against 0.67695), and
  mscn_2048d_dual's within 1.04e-5 to 5e-5 (its min over the interval is at `X = 0.9999`, where both
  copies nearly agree), below the default `verified_margin` of 1e-4 and at the old folded 1e-5, so
  no interval there could ever verify. A folded property takes `verified_margin` at most
  `folded_margin` (default 1e-5, nn4sys' preset 1e-6), and with it the search in float64 (`dtype`, unless it is set):
  the bounds are over the float64 network and the outer float64 intervals (`NnProblem::net`),
  rounded to nearest. With `folded_rounding` (nn4sys' preset) each part's margin is `folded_margin`
  plus `ROUNDING_CHAINS` (8) times a bound of the float64 rounding of one pass through its folded
  network (`_rounding`): per layer the interval of its values on each case's interval (magnitudes
  `m`, widened by 1e-9) and the error `e' = |W| e + gamma_(K+2) (|W| m +
  |b|)`, Higham's bound of a sum of `K` products and a bias (`gamma_k = k u / (1 - k u)`,
  `u = 2^-53`), a residual sum rounded once more, an activation twice its Lipschitz constant times
  `e` (its line built on bounds off by `e`) plus its own rounding. A bound of the verifier is a few
  such chains of products over the same layers and magnitudes: the forward pass, at most three
  refinement passes, CROWN's backward pass (its matrices and their use), the folded constants
  and the check, so 8 of them. This is a derivation over the layers' arithmetic, not a machine
  proof of the C++ code. On mscn_2048d_dual the bound is at most 9.3e-8 per pass (8 chains:
  7.5e-7, so a margin of 1.75e-6, under the property's 1.04e-5), mscn_2048d 8.6e-9, mscn_128d_dual
  5.9e-10, mscn_128d 9.9e-11; a Python test checks it against the float64 network's error to an
  extended-precision evaluation and below the margin. It takes about 1 s per part on the GPU (9 s
  for cardinality_1_11080). The margin is not a buffer against the float32 graph of the scoring:
  on 240 intervals of seed 1001's dual instances (201 points each) the float32 and float64 outputs
  differ by at most 2.6e-7 (measured, not a bound; an accepted risk at this margin). With
  `folded_bounding` a folded property takes the zonotope without error slots under CROWN's
  backward bound, no slope steps, 8 pieces per split and 3 refinement passes (`FOLDED_BOUNDING`);
  with `parts_second_round` the parts that their share leaves open get a second round in the time
  the others left. nn4sys' preset turns all three on; every other preset keeps the defaults, the
  behaviour before. mscn_2048d_dual (seed 1001, A100, real
  runner): cardinality_1_1, 1_240 and 1_360 unsat in 6, 120 and 156 s of 20, 140 and 160 (all
  unknown before); 1_480 and larger stay unknown (each case needs hundreds of intervals, and the
  folded net computes all 11 rows of a set, 10 of them constant). On 31 sampled nn4sys rows no
  verdict changes except mscn_128d_dual's cardinality_1_240 (unknown to unsat), whose rows take
  about half the time (100 to 48 s on 1_7300); lindex, pensieve and mscn_2048d are as before.
- **ReLU pairs (relusplitter).** ReluSplitter inserts before the first ReLU layer a layer of
  pairs `h_r = relu(t)`, `h_s = relu(-t)` with `t = W1[r] x + b1[r]` and `W1[s] = -W1[r]`,
  `b1[s] = -b1[r]`, which the next layer reads through the columns `c = W2[:, r]` and
  `W2[:, s] = -c`. Then `c h_r + W2[:, s] h_s = c (relu(t) - relu(-t)) = c t` for every real `t`
  (`relu(t) - relu(-t) = t`: one of the two is 0, the other `|t|` with the sign of `t`), so the
  two layers are the one affine map `W2[:, P] (W1[P] x + b1[P]) + b2`, `P` one neuron of each pair,
  with the next layer's activation. `_merge_relu_pairs` folds a dense ReLU layer whose neurons all
  pair up so, exactly (the bits of the rows and columns compared, -0 as 0), and only those; the
  product is float64's (exact for ReluSplitter: each row of `W2[:, P]` has one entry, 1 or -1).
  The pairs are what made the split networks hard: each pair is two unstable neurons whose
  relaxations add up to twice the error of the one linear map. After the merge the split
  networks are their base networks with float64 sums of the biases. Four of seed 213's split
  instances stay hard on the base networks (alpha,beta-CROWN: 20 to 33 s); relu-bab proves two of
  them (4.7 and 55 s of 180, zonotack: unknown), so the relusplitter preset takes relu-bab.
- **ml4acopf (Phase 4).** Its `linear-nonresidual` networks replace sin, cos and the sigmoid by
  sums of ReLUs over thresholds: `x - t_k` broadcasts a value against a constant to more entries,
  which lowers as a gather that repeats the value first. They also compute `C h^T` with the batch
  axis transposed: a Transpose of a row `(1, n)` makes a column (a flag on the value, the same
  entries), a MatMul of a constant matrix from the left keeps it a column as a dense layer, and a
  Transpose makes it a row again; any other operator on a column refuses. A dense chain whose layer
  exceeds `max_elements` now goes layer by layer. The three networks lower (122 layers) and give
  onnxruntime's output to 2e-6. The residual ones reduce the angles mod 2 pi by Floor. The plain
  ones take `Activation::sin` and `Activation::cos` of angle differences (CORA.cpp only): the
  tangent at the middle with radius `d^2 / 2` (`|f''| <= 1`), or slope 0 over the range's interval
  (the ends' values, 1 or -1 where an extremum may lie inside) where that is narrower, both widened
  by the rounding; Where, Equal and Expand fold as constants.
- **Convolutions in C++.** A convolution's rows are the patches of its input times the kernel as a
  matrix (im2col); its transpose multiplies by the kernel's transpose and folds the patches back
  onto the input pixels (col2im), so `W^T y` costs what `W x` does (`conv2d.cpp`). The generator rows of a batch of
  zonotopes `(B, q, n)` are just more rows, so the propagation, the reverse pass, CROWN's bound and
  the attacks run unchanged on them; `evaluate` takes them too, so the bounding `zonotope` bounds any chain.
- **Slot budget.** When one set of the batch does not fit `memory_budget` (a wide convolutional
  net with an error slot per neuron), the conzonotope bounding halves the error slots per layer,
  then the input generators, until it fits; the errors without a slot go to the interval center
  (sound, looser) and the backward bound keeps the margin. `stats` reports `slot_budget` and
  `init_gen_budget`. How many sets go into one batch is `batch_memory_budget` (0: `memory_budget`):
  on a GPU, run_instance.py sets it to 0.8 of the free memory, so the batch grows and one set's cuts
  stay those of the 1 GiB default (the larger sets cost more per interval than the batch saves).
- **Memory check.** The front end builds a Gemm's matrix after a convolution from chunks of unit
  vectors (malbeware's identity of 61504 entries alone was 29 GiB). `run_dev_set.py
  --one-per-network` runs the first instance of each network of a dev set, and `score.py
  --max-rss-mib M` lists every instance whose peak RSS exceeds M and exits with 1.
- **Property.** VNN-LIB 1.0 is read with the semantics of the scoring's parser, 2.0 by the
  reference parser (`vnnlib`), every assertion in DNF and the conjunction multiplied out; the cases'
  polytopes are stacked and padded with the rows `0 <= +inf`.
- **Several networks (VNN-COMP 2026's isomorphic_acasxu, monotonic_acasxu).** A 2.0 query may
  declare networks `f` and `g` (`equal-to` or `isomorphic-to`); the instance's network field is then
  a literal list `"[('f', 'a.onnx'), ('g', 'b.onnx')]"`. Their inputs and outputs are stacked in the
  order of declaration, and an input constraint on several inputs is a relation of the case.
  `cora.nn.joint_network` reduces it to the single-network verify: an equality of two inputs
  (`X_g[i] == X_f[i]`) makes one an affine image of the other, the intervals bound the
  representatives (tightened by the inequalities), each independent inequality (`X_g[0] <= X_f[0]`)
  is a new input (its slack, bounded by the interval and its right side), and a representative that
  an inequality determines is clamped into its interval by a first ReLU layer (`lo + relu(e - lo) -
  relu(e - hi)`). The interval of the new inputs maps onto a superset of the feasible inputs (unsat
  is sound), each point of it onto feasible inputs. The joint network is that front and the networks
  side by side (block-diagonal layers; dense networks of the same depth and activations); the unsafe
  polytopes are those of the stacked outputs. A candidate is checked on the original property: the
  scoring's replay of each network (onnxruntime on the float32 inputs) must be `CORRECT`, and every
  assertion on outputs must hold with the networks in float64 too. The counterexample gives per
  network its inputs, then its outputs (`X_f, Y_f, X_g, Y_g`), as the scoring reads it. One input
  set (one case) is supported.
- **Nonlinear properties (adaptive_cruise_control_non_linear).** A 2.0 property with products of
  variables, inputs compared with outputs or `!=` is no union of polytopes: `cora.nn.nonlinear_property`
  decides it on intervals of the input. The outputs on a batch of intervals are bounded by
  `evaluate_zonotope_batch`, widened by a forward error bound of the float32 evaluation (the
  scoring's onnxruntime replay: adaptive_cruise_control's clamp to 100.001 reaches 100.0011 in
  float32 where the real network gives 100.001, and those are its counterexamples), and every
  assertion is evaluated in three-valued logic on intervals as the scoring computes it (float32
  constants, each operation widened by 2^-23). A variable compared with constants alone (`Y ==
  0.0`, `(- X[0,1]) >= 0.0`) is split into cells (the constants and the float32 values between
  them), so `Y == 0` and `Y != 0` never both may hold. An interval where some assertion cannot hold
  is safe; the others are halved along the widest input, their centers, corners (and one float32
  step inside them) and random points replayed by onnxruntime, and a point that meets every
  assertion is `sat` once the scoring's check says `CORRECT`.
- **Check.** C++ calls the Python check back for every candidate: onnxruntime's output of the
  float32 point, then VNN-COMP's checker of the written counterexample (`cora.nn.counterexample`); only
  a `CORRECT` one ends the search.
- **Backend.** `load(..., backend="eigen")` gives the network numpy weights (Eigen), `"torch"` torch
  tensors on `device`; `run_instance.py --backend` (or `CORACPP_VNNCOMP_BACKEND`) picks it, CUDA
  takes torch. The default `"auto"` (`choose_backend`) takes torch for a network with a convolution
  and eigen for a dense one. At `CORACPP_NATIVE=OFF`, one BaB iteration of a cifar100 ResNet takes
  160 s on eigen and 61 s on torch, and of a tinyimagenet one 562 s and 273 s (2 threads).

## Strategies, chosen by name

The option names follow CORA's `options.nn` (`nn/+nnHelper/validateNNoptions.m`,
`nn/@neuralNetwork/verify.m`). Each strategy kind has a registry; a program registers its own under a
name (`register_attack`, `register_bounding`, `register_heuristic`, `register_input_split_heuristic`
in C++, `cora.register` with the option's name in Python); a name of the library is refused. Every point of an attack is checked. The
`unsat` of a registered bounding is not checked and carries no certificate: the result names the
bounding in `trusted`. In Python:

```python
@cora.register(cora.nn.NeuralNetwork.verify, "corners", "falsification_method")
def corners(task):  # task.net, task.lo, task.hi, task.A, task.b, task.poly_case, task.seconds
    return np.concatenate([task.lo, task.hi])

options = cora.nn.NnVerifyOptions(falsification_method="corners")
result = cora.nn.verify_instance("net.onnx", "prop.vnnlib", 60, options)
```

| Option (`NnVerifyOptions`) | Interface | Built-ins |
| --- | --- | --- |
| `falsification_method` | `Attack::run(problem, deadline, rounds)` | `pgd`, `fgsm`, `center`, `zonotack` |
| `bounding_method` | `Bounding::prepare`, `Bounding::branch_and_bound` | `zonotope`, `conzonotope`, `zonotope-alpha` |
| `input_split_heuristic` | zonotope: `(problem, lo, hi, cases) -> dimension`; conzonotope: a `Heuristic` | `largest-radius`, `most-sensitive-input-radius`; CORA's ten |
| `neuron_split_heuristic`, `relu_constraint_heuristic`, `input_generator_heuristic` | `Heuristic`: `score(l, u, er, sens, grad)`, `look_ahead` | CORA's ten (`computeHeuristic`), `fsb` |

CORA's ten heuristics: `input-radius`, `least-unstable`, `least-unstable-gradient`, `most-unstable`,
`gap-sensitivity`, `product-sensitivity`, `centered-sensitivity`, `most-sensitive-approx-error`,
`most-sensitive-input-radius`, `zono-norm-gradient`. `cora_vnncomp_options(category)` is CORA's
`getDefaultVNNCOMPoptions` with the benchmark's own changes. `vnncomp_options(category)` adds
Phase 2's bounds (`zonotope-alpha`, `backward_bound`; `alpha_method` `zonotope` for acasxu, `crown`
else), except for sat_relu: its many small intervals keep CORA's `conzonotope` bounding without
CROWN, which scores 980 on dev seeds 1001 and 1002 against 960 and 940 (the slopes cost more than
they decide). traffic_signs gives the attack nine tenths of the time (`attack_time_share` 0.9): its
binarized networks' bounds rarely decide, and the share scores 330 and 250 on seeds 1001 and 1002
against 300 and 240. metaroom, soundnessbench and tinyimagenet take no alpha-CROWN steps
(`alpha_iterations` 0): on the first 40 instances of seed 1001 they score 380, 60 and 60 against
370, 50 and 50, tinyimagenet in half the time; cifar100 keeps them (70 against 60), and cgan and
collins score the same either way. On the three, 3 steps or `optimize_gap` 0.1 score no more. nn4sys
keeps CORA's `conzonotope` bounding without CROWN and gives the attack a twentieth of the time
(`attack_time_share` 0.05): lindex's thousands of small cases go chunk by chunk, and the preset
scores 450 against 400 on dev seed 1001 (19 lindex instances unsat against 14; pensieve and mscn the
same).

lsnc_relu takes no alpha-CROWN steps either. Its intervals are verified by the refinement (an empty
child), and on instance 0 of seed 1001 the steps took 27 s of 57 s and verified none of 7410 sets.
Without them, the 8 sample rows of each dev seed (25 s) give 2 sat against 1 sat (0 unsat either
way), and instance 0 closes as unsat in 250 s. Its children also leave the refinement once a pass
moves their interval by at most 0.03 (`refinement_min_move`), and its networks run on torch (a
product: `choose_backend`). Together, instance 0 closes in 126 s (156 s on torch alone); the sample
rows' verdicts stay the same (2 sat, 14 unknown), since the official timeout is 25 s.

On a CUDA device (A100) the sets of lsnc_relu are tiny (6 inputs), so a batch of 1024 sets is bound
by kernel launches, not arithmetic: instance 0 of seed 1001 closes as unsat in 46 s at 1024 sets
per batch, 18 s at 4096 and 12 s at 32768 (3.4 GiB peak). `run_instance.py` therefore takes
`mini_batch_size` 32768 for lsnc_relu on CUDA (`GPU_MINI_BATCH`). Soundness: the sets of a batch
are propagated and bounded independently (every step is per row), so the batch size changes no
bound and only the order in which the open intervals are taken; the verdict is unsat only when the
queue is empty, whatever the order. The 8 sample rows go from 3 sat and 5 unknown to 3 sat and
5 unsat.

yolo_2023 (TinyYOLO, 8099 of 8112 inputs moved) takes crown-bab on plain CROWN's layer bounds
(`refinement_method` crown-bab, `crown_bab_search`, `native_conv`, `relu_bab_crown_iterations` 0).
Under the per-set memory budget the input-split zonotope keeps 31 input generators and no error
slot, so its root margin is about -3e5 and no interval is ever verified (final VNN-COMP'26 run: 72
of 72 unknown). CROWN's layer bounds of the root take about 27 s and decide most instances there: 10
of 13 sampled dev instances of seed 1001 unsat in about 30 s each, none before. Alpha-CROWN's steps
on the layer bounds (20 or 5) take the whole 300 s, and `crown_bab_fsb` 4, `crown_bab_steps` 10 or
slope steps for 0.15 of the time close none of the other three (root margins -2.4 to -0.2).

- **PGD** (CORA's `computePGDAttack`): per interval `pgd_restarts` samples (as many as the memory
  budget holds), the center first, sign steps of `pgd_step_size` times the interval radius on the
  objective (per polytope the violated rows' excess plus a tenth of the worst row, the best polytope
  of the case), decayed by `pgd_decay` at `pgd_decay_at`, projected into the interval, in rounds
  until the deadline. When the first step shows that `pgd_min_steps` steps would not fit in the time
  left (a wide conv net), each interval keeps fewer restarts (CORA.cpp only; small networks never
  shrink). **FGSM** is one step of the full radius from the center, **center** the centers.
- **zonotope:** the output zonotope of `NeuralNetwork::evaluate` (DeepZ) per interval, the naive
  branch and bound of input splits (`num_splits` pieces), the centers of the open intervals as
  candidates.

## CORA's verify in the latent space

`bounding_method` `conzonotope` is CORA's `neuralNetwork/verify` with `refinement_method` `zonotack`
(Koller et al., ICLR 2026, Algorithm 1), batched: `private/priv_zono_batch` propagates the zonotopes,
`private/priv_verify_zonotack.cpp` holds the algorithm.

- **Sets:** a batch of zonotopes is the center `c (B, n)`, the generators as rows `G (B, q, n)` and
  the radius `dr (B, n)` of CORA's interval center. The input gets `num_init_gens` generators (chosen
  by `input_generator_heuristic`), each activation layer at most `num_approx_err` error generators
  (chosen by `approx_error_order`); the rest of the errors goes into `dr`. The output's first factors
  are the input's, so constraints on the output are constraints on the input. The sensitivity that
  orders the slots (`sensitivity*length`) is computed only if some layer has slots for some but not
  all of its neurons (tinyimagenet's preset has none, and the 200-output Jacobian costs a pass).
- **Lines:** a ReLU takes CORALean's relaxation, which is CORA's `poly_method` `bounds` in the reals.
  Sigmoid and tanh take CORA's `bounds` (the secant, the errors at the extreme points of
  `f(x) - m x`) or CORALean's `singh`.
- **One iteration:**
  1. the check (ICLR Eq. 8): an interval is verified when every polytope of its case is excluded by
     a row whose lower bound exceeds `verified_margin`;
  2. `bab_falsification_method`: `zonotack` tries, per row of every open polytope, the input point of
     the output's vertex least in that row (`beta = -sign(A_i G_y)`); `center` and `fgsm` too;
  3. the split rows on the factors: `num_dimensions` input splits, `num_neuron_splits` neuron splits
     (at zero or the middle) into `num_splits` pieces, the ReLU rows `ReLU(x) >= 0`, `ReLU(x) >= x`
     of `num_relu_constraints` neurons, each chosen by its heuristic;
  4. every combination of pieces is a child; per child and open polytope Prop. 2 turns the unsafe set
     into rows on the factors, Fourier-Motzkin (`polytope_bound_approx_max_iter` passes) bounds the
     factors, the hull over the polytopes rescales the input, which is propagated again,
     `refinement_max_iter - 1` times. An empty child is verified. A child that is empty, or whose
     input interval did not move in a pass (the next pass would repeat it), leaves the passes
     (CORA.cpp only: the same children and intervals as CORA's fixed count, with fewer propagations;
     lsnc_relu instance 0 needs half the Fourier-Motzkin and propagation time).
     `refinement_min_move` > 0 (CORA.cpp only, default 0) also lets a child leave once its interval
     moves by at most that much in the factors' `[-1, 1]` (a looser interval, never an unsound one).
- **Queue:** `mini_batch_size` sets per batch (`half-half`: half from the front, half from the back),
  the children in front (`verify_enqueue_type`), at most what `batch_memory_budget` holds; a batch starts
  only if the last one's time fits before the deadline, and the deadline is checked per chunk. Out
  of memory, the ReLU rows and then the batch shrink as in CORA. `stats`: `batch_size` (at the
  start), `queue_peak`, and `verified_sets` as the sum of `check_verified` (intervals the check
  decides, the `beyond_side_sets` among them, which hold no input on the sides they remember) and
  `empty_children` (children of the refinement that are empty); `point_children`
  counts the children that are points, checked and kept in the queue (a point the check does not
  confirm is not verified). A child whose bounds left the float range (`nonfinite_children`) is
  neither empty nor refined again: it stays unresolved, so the verdict is at most `unknown`.
- **Deadline inside the steps:** every pass (the zonotope forward, the sensitivity, the reverse and
  backward passes, the interval gradient, the attack's gradient) checks the deadline once per layer
  (`check_deadline`), and candidate points are evaluated in chunks. A pass that reaches it raises
  `special_error` (`is_deadline` tells it apart): the batch stays open, an attack step finds
  nothing, and verify answers within about one layer's time of its budget (a cifar100 ResNet: 26.3 s for 26 s, was 39.6 s; tinyimagenet:
  30.5 s for 30 s, was 114 s). alpha-CROWN returns its best bound instead, once it has one.
- **Fourier-Motzkin:** `fourier_motzkin_order` `cora` takes a row's sum minus the term (fast);
  `coralean` sums the other terms in CORALean's order (`contractHalfspace`), bit for bit the oracle's
  on lean. `ConZonotope::approximate_bounds` has the same switch (`BoundsOptions::order`).
- **Gradients** (`zono-norm-gradient`, `least-unstable-gradient`): the gradient of the output's
  F-radius with respect to each generator's value. With `exact_backprop` (CORA's default, on) it is a
  hand-written reverse pass through every layer: the slopes, offsets and errors of the lines depend
  on `l` and `u`, and so on `G` and `dr`, through the split clamps too (the Python reference of
  Phase 1 did this by autograd). The pass is written on the Tensor operations, so it runs on every
  backend; libtorch's autograd would tie it to torch, and no code outside the backends branches on
  one (docs/architecture.md). With `exact_backprop` off the slopes are held, which is
  `|G_g|^2 / (v_g F)` for the row `g` of the value `v_g`. The input generators' heuristic
  (`num_init_gens` below the input dimension) takes the gradient through the interval propagation,
  written out.
- **zonotope-alpha:** CORA's verify whose check runs `alpha_iterations` projected Adam steps on the
  ReLU slopes of the open sets (from `u / (u - l)`), ascending the sum over the open polytopes of
  their best row's lower bound. The gradient is a hand-written reverse pass (the one of
  `exact_backprop`, seeded with the margins), exact through the bounds of the later layers; a ctest
  checks it against the central difference. A set leaves the loop once it is verified.
- **alpha_method:** `zonotope` (the default) optimizes the slopes of the zonotope's lines, so every
  later layer's bounds move and a step costs a forward and a reverse pass of the sets; `crown`
  optimizes CROWN's lower ReLU slopes per specification row in the backward pass (alpha-CROWN) over
  the zonotope's bounds, so a step costs one backward pass and its reverse, `(B, P K, n)` per layer.
- **optimize_gap:** the slopes and the dual multipliers are optimized only for open sets whose worst
  open polytope's best row is below 0 by at most this share of the row's width (inf: all).
- **backward_bound:** the check also bounds every row by CROWN's backward pass over the input
  interval and takes the better of it and the zonotope's bound. Its cost is `(B, R, n)` per layer,
  so it stays cheap on wide layers. R counts only the rows of the polytopes that the zonotope left
  open in some set of the batch (each row's bound is its own, so the verdicts do not change);
  alpha-CROWN does the same. A robustness property of 199 rows whose zonotope excludes most classes
  costs a few.
- **check_crown_rounds (0: off):** the check's propagation takes CROWN's bounds of the layer inputs
  as relu-bab's root does (below), `check_crown_iterations` alpha-CROWN steps per row; the split
  clamps apply after the intersection (each is a true fact of its set), so it stays sound.
- **dual_certificate:** the check also bounds every row of the open sets by weak duality under the
  rows `C beta <= d` of the factors: each split of the set (`x >= 0` or `x <= 0` of the neuron's
  input) and the three faces of the `dual_relu_rows` crossing ReLUs of the largest error. For any
  `lambda >= 0`, `min a^T y >= a^T c - |a| dr - |G a + C^T lambda|_1 - lambda^T d` (beta-CROWN's
  bound in the latent space); `dual_iterations` projected Adam steps choose `lambda` in the search
  dtype, and the bound of the best `lambda` is evaluated again in float64.
- **Frozen zonotope (the groundwork of a ReLU-split branch and bound):** `priv_split_table` takes one
  propagation's crossing ReLU neurons once (their input generators, centers and error radii). Split
  in a fixed order, the nodes of one depth share these rows `R` and differ in their signs `s`: node
  `n` holds `s_j G_j beta <= -s_j c_j + dr_j` (`s_j = -1`: the input at least 0, `+1`: at most 0,
  as the splits above), so a step's `lambda C` costs `(lambda * s) R` and no step needs a node's
  own matrix (`priv_dual_lower_signs`; a child starts at its parent's multipliers, 0 for its new
  row). The bound is the same weak duality, sound for any `lambda >= 0`, evaluated again in
  float64. The steps work on rows of 1-norm 1; the bound takes `lambda / norm` on each node's
  unscaled rows and offsets, so no rounded scaled row enters it: one certificate,
  `priv_dual_certificate`, for `priv_dual_lower`, `priv_dual_lower_signs` and
  `priv_dual_lower_phases`; the latter two on rows all nodes share, one per coefficient pair of
  `G_in`, `G_out` (`R`, `-R`; the phases' seven: `G_in`, `-G_in`, `G_out`, `-G_out`, `G_out - G_in`,
  `G_in - G_out`, `G_out - sigma G_in`), a node's multipliers and offsets on its own blocks' rows.
- **relu-bab (`refinement_method`):** a ReLU-split branch and bound on the frozen root zonotope.
  - **Root:** one propagation per input interval, its slopes optimized (`zonotope-alpha`,
    `relu_bab_alpha_iterations` steps without patience, default 0: on cifar100 CROWN's bounds
    below proved as many without the 20 s of steps; with fewer slots than neurons these steps are
    not compared with CORALean), with a generator for each input dimension
    (at most `relu_bab_init_gens`) and a slot for every crossing neuron's error, as
    `relu_bab_memory_budget` (0: 3/4 of the batch budget; the nodes' chunks take a quarter)
    allows: fewer slots first, then fewer generators. Two passes count the crossing neurons per layer (the second, of the tighter net,
    fewer), so no slot is spent on a stable neuron. `relu_bab_slotless` counts the crossing neurons
    whose error stays in `dr` (slack in each row). Another activation layer (exp, reciprocal,
    product: vit_2023's attention) keeps the batch net's slots, so its errors stay factors and its
    bounds finite (without them every exp's error went to `dr` and the exps' bounds overflowed).
    With `backward_bound` the root also takes CROWN's backward bound of the rows the zonotope left
    open, as the check does (it holds over the interval, so a polytope it excludes needs no node).
    The open polytopes go weakest first; one left open ends the search (unknown).
  - **Nodes:** the crossing neurons split in the order `relu_bab_order`: `output`, the largest
    `|w_k|` at the neuron's slot factor first (its error's slack in the polytope's row), or `error`,
    the largest line error first. The open nodes are parts of at most 1/16 of
    `relu_bab_frontier_bytes` (0: a quarter of the batch budget), all of them at most that: the
    last part's children first, so breadth first while they fit, then deeper. Each node is a sign
    vector, its bound `priv_dual_lower_phases` (`relu_bab_dual_steps` steps from its parent's
    multipliers, kept in the search dtype; the root `relu_bab_root_steps`), in chunks of a quarter
    of the batch budget. Besides its splits a node holds the triangle faces of the next
    `relu_bab_faces` neurons of the order. A node is verified when some row's float64 bound exceeds
    `verified_margin`; it is dropped as infeasible when Farkas' certificate holds
    (`relu_bab_farkas_steps`, 0: off; on cifar100 it pruned almost no node at the cost of a second
    ascent per node), some `mu >= 0` with `min_beta mu^T (C beta - d) > verified_margin` over the
    interval (the same bound with `w = 0`; an infeasible node's own bound grows too). The weakest
    nodes' Lagrangian minimizers go to the confirm check (`relu_bab_witnesses`).
  - **Rows of split j:** `s_j = +1` (inactive, `y = 0`): `G_in beta <= -c_in + dr_in` and
    `|G_out beta + c_out| <= dr_out`; `s_j = -1` (active, `y = z`): `-G_in beta <= c_in + dr_in`
    and `|(G_out - G_in) beta + c_out - c_in| <= dr_in + dr_out`. They share the table's rows, so
    `lambda C` is two products with the shared `G_in`, `G_out`. An unsplit neuron's faces over its
    bounds `[l, u]`: `y >= 0`, `y >= z` and the chord `y <= sigma z + max(-sigma l, u - sigma u)`,
    `sigma = u / (u - l)` rounded up (a larger slope is a true face too; the offset holds at both
    ends, `priv_relu_chord_offset`), each with `delta` at its worst.
  - **Soundness:** for every input of the interval there is one `beta` (the input factors and the
    slots' error factors) at which every layer is its affine form up to `delta`, `|delta| <= dr`: `z
    = c_in + G_in beta + delta_in`, `y = c_out + G_out beta + delta_out`. A phase is a true fact of
    the inputs on its side (inactive: `z <= 0`, `y = 0`; active: `z >= 0`, `y = z`), and its rows
    are those facts with each `delta` at its worst, so a split only intersects. This needs every
    error that is not a factor in `dr` (never dropped) and one `beta` for `G_in` and `G_out` (one
    column order, later columns zero, as `priv_split_table` pads them). The frozen lines and clamps
    of later layers are not re-derived. unsat only when every open polytope's frontier is empty.
  - **CROWN's bounds at the root (`relu_bab_crown_rounds`, default 1, 20
    `relu_bab_crown_iterations`):** before the slopes, the input `z_k` of every activation layer
    after the first is bounded by `priv_backward_lower` started at layer k (`priv_crown_bounds`,
    `ZonoBackward`): rows `e_i` and `-e_i` of the crossing neurons of a ReLU layer (every
    neuron of another activation but a product, whose line is its input set's) go back through the
    earlier layers, each by a relaxation at its bounds so far (a ReLU: the chord above with `priv_relu_chord_offset`, a slope in `[0, 1]` below, CROWN's
    `1` where `u > -l` else `0`, or `relu_bab_crown_iterations` projected Adam steps of size
    `relu_bab_crown_step` per row, each row's best bound over the steps; another activation: the
    parallels of the zonotope's line at those bounds, a product's on the recorded input set), down to
    the input interval. Each bound is intersected with the zonotope's (`l = max(l_z, l_c)`,
    `u = min(u_z, u_c)`; a non-finite or empty intersection keeps the zonotope's), and the zonotope is
    propagated again with its lines, slots and clamps at the intersection (`ZonoNet::forward`'s
    `bounds`, the slope steps' too); a round repeats both on the new record. The gradient of the
    slope steps is 0 in a bound the intersection held (`held_l`, `held_u`). The slope steps return
    the slopes of their best step (the weakest open polytope's best row), not the last.
    **Soundness:** for every input `x` of the interval, the true input `z_k(x)` of layer k satisfies
    every earlier layer's relaxation at bounds that hold for the true inputs (induction over the
    layers: a valid lower line `sl z + bl <= f(z)` and upper line hold on `[l, u]`, which contains
    the true `z`), so `Lambda^T z_k(x)` is at least the backward pass's affine function of `x`, at
    least its minimum over the interval: `l_c <= z_k(x) <= u_c`. Both `[l_z, u_z]` (the zonotope's)
    and `[l_c, u_c]` hold, so their intersection does. A line of the zonotope (ReLU, exp, ...) built
    over any interval that contains the true input encloses the activation at it, which is all the
    soundness of the zonotope (and of the frozen zonotope's faces over `[l, u]`) needs; the bounds
    only narrow the lines' domains and may make crossing neurons stable (exact lines, no split).
    Rounding: float64 nearest, as the backward bound. A known limit: the layer bounds can
    miss the true range by the rounding of the largest intermediate term (a bias of `2^20` that a
    later layer cancels: by `2^-34`). `verified_margin` is a buffer for that in the final decision,
    not a proof; it grows where the values are large (Rounding above).
- **crown-bab (`refinement_method`):** a ReLU-split branch and bound whose node bound is CROWN's
  backward pass with the splits as Lagrange multipliers (beta-CROWN), `priv_crown_bab`.
  - **Root:** as relu-bab's (its slots, CROWN's bounds of the layer inputs at
    `relu_bab_crown_rounds`); the polytopes the zonotope leaves open go weakest first, each with its
    own search over its real rows. The crossing ReLU neurons of the root's bounds (U of them) are
    the only ones a node splits; the bounds of every layer stay the root's, a split neuron's
    clamped to its side.
  - **Roots at once:** with several open polytopes, every real row of them is first bounded as
    the search's root (`priv_crown_bab_roots`: no split, `crown_bab_root_steps` slope steps, rows
    in chunks of the memory budget); a polytope with a row above `verified_margin` needs no search
    (tinyimagenet_2024: 185 of 199 polytopes in 0.2 s, each before had its own root).
  - **Measured settings:** vit_2023 with `relu_bab_crown_iterations` 0 (alpha-CROWN's layer
    bounds took the whole 100 s on its attention; CROWN's take 4 s); tinyimagenet_2024 with
    `relu_bab_init_gens` 256 (the root's slot net with every input a generator ran out of GPU
    memory, in relu-bab too).
  - **Node bound:** `priv_backward_lower` with `ZonoBackward::split_sign` (per ReLU layer, -1: the
    input `z >= 0`, active; +1: `z <= 0`, inactive) and `beta`. A split neuron's bounds are clamped
    to `[max(l, 0), u]` or `[l, min(u, 0)]`, so its line is the identity or zero; each row adds
    `max(beta, 0) sigma z` to its Lagrangian at the layer's input (its Lambda there gains
    `max(beta, 0) sigma`). `crown_bab_steps` projected Adam steps (`crown_bab_root_steps` at the
    root) on the per-row lower slopes in `[0, 1]` (step `crown_bab_alpha_step`) and the
    multipliers `>= 0` (`crown_bab_beta_step`); the gradient in beta is `sigma` times the row's
    `z` at the minimizing corner (the reverse pass of the slopes'). A child starts at its parent's
    slopes and multipliers (0 for its new split, whose gradient was 0). Each row keeps its best
    bound over the steps and its parent's (the parent's inputs contain the child's). A node is
    verified when some row's bound exceeds `verified_margin`.
  - **Kept lines (`ZonoLineCache`):** the lines of the layers that are not ReLUs (a product's
    from its recorded input set, a softmax's upper line, exp, reciprocal) depend on neither the
    rows nor a node's split signs, which clamp ReLU bounds only; the search's passes compute them
    once per record and dtype and reuse the same tensors (bit-identical bounds; vit_2023's
    products read every generator of the root's set in each pass before).
  - **Branching:** each open node splits the unsplit neuron of the largest chord loss
    `-min(Lambda, 0) b_u` (`ZonoBackward::intercepts`, BaBSR's intercept score) in its best row; none
    above 0: the widest one (`min(-l, u)`). Children: the inactive and the active side. With
    `crown_bab_fsb` > 1 (filtered smart branching), the node's `crown_bab_fsb` best neurons by that
    score each get their two children bounded by one pass at the node's slopes and multipliers,
    and the neuron whose worse child is best is split (a choice only: no bound is taken from it).
  - **Search:** a stack of batches, the last batch's children first; at most `crown_bab_batch`
    children per pass (fewer when the passes' estimated bytes exceed `crown_bab_memory_budget`, 0:
    half the batch budget; halved on out of memory). The open nodes' bytes are at most `relu_bab_frontier_bytes` (0: a quarter of
    the batch budget), else unknown; a node with every crossing neuron split still open: unknown.
  - **Search dtype (`crown_bab_search`):** the steps run on a copy of the net, the record's layer
    inputs and bounds in the search `dtype` (float32), without the option in float64; either way
    each batch's best slopes and multipliers per row (clamped to `[0, 1]` and `>= 0`) are evaluated once more in float64 on the record itself,
    and only that float64 bound decides, is kept and is compared with a parent's. The slopes of
    affine-bab's forms keep their float64 steps (one small pass per step; float32 slopes left one
    held-out tinyimagenet row open that the float64 ones close). The steps only
    choose the slopes and multipliers, which any values make sound.
  - **Counterexamples:** each row's minimizing corner of the input interval (`ZonoBackward::corner`)
    at the root and at the `crown_bab_witnesses` weakest open nodes of each batch goes to the
    network's check; only a checked point is sat.
  - **Soundness:** fix a node and an input `x` of the interval on its sides (`sigma_j z_j(x) <= 0`
    for every split j). Every layer's true input lies in its bounds: the root's bounds hold on the
    whole interval, and a split neuron's true input is on its side, so its clamped bounds hold.
    Hence every line holds at the true inputs (the identity or zero is exact on the side), and for
    every row `c^T y(x) >= c^T y(x) + sum_j max(beta_j, 0) sigma_j z_j(x)`, the right side being at
    least the backward pass's affine function of `x` (each layer's line, Lambda's signs, as CROWN),
    at least its minimum over the whole interval. So for any slopes in `[0, 1]` and any beta the
    bound holds on the node's inputs (weak duality: beta are the multipliers of the split
    constraints), each step's does, and their maximum. An infeasible node's bound may grow without
    limit, which is sound (no input). The parent's bound holds on a child's inputs (a subset). Each
    split divides a node's inputs into its two sides, so the leaves' inputs cover the interval:
    unsat only when every leaf is verified. Rounding: float64 nearest, as the backward bound. The
    node bound at beta 0 can be below the unsplit one (the identity of an active split is taken over
    the whole interval, where `z` can be negative); the multipliers recover it, and the parent's
    bound is kept.
- **affine-bab (`affine_bab`, within crown-bab):** on a net whose only activation is the ReLU,
  each open polytope of one real row is first searched on the root's *affine form*
  (`priv_affine_bab`), for at most `affine_bab_time_share` of the time left; a row it leaves open
  goes to crown-bab's search as before.
  - **Form:** every crossing ReLU gets one slope `a in [0, 1]`, below and above
    (`ZonoBackward::one_slope`): on `[l, u]`, `relu(z) - a z` lies in `[0, 2h]` with
    `2h = max(-a l, u - a u)` (`priv_relu_chord_offset` at `a`; convex in `z`, 0 at the kink's
    side, so its maximum is at an end), i.e. `y = a z + h + h e`, `e in [-1, 1]`. With these lines
    every layer is affine in the factors `e in [-1, 1]^n`: one per input dimension (`x = x_0 +
    r e`) and one per crossing neuron (U of the root's bounds, `n = n_0 + U`). The form of a row
    (a crossing neuron's input `z_j = c_j + A_j e`, an output row `c_0 + d e`) is read from one
    `priv_backward_lower` pass (`ZonoAffineRows`): the coefficient of an input factor is the row's
    Lambda at the input times the radius, of a neuron's factor its Lambda at the neuron's output
    times `h`, and the center is the pass's value plus the coefficients' 1-norm (the pass's value
    is the form's minimum over the interval). No layer's generator matrix is built: tinyimagenet's
    forward zonotope with every input a generator did not fit the GPU; the U rows of `n`
    coefficients do (1818 rows of 11226 there).
  - **Slopes (`affine_bab_slopes`):** `crown` (default): per row, the root's optimized lower slope
    (`priv_crown_bab_slopes`, `crown_bab_root_steps` steps for all open rows at once) where the
    row's Lambda is not below 0, the chord where it is; then the form's root bound is CROWN's
    optimized one (the pass is the same). `chord`: the chord everywhere (the zonotope's line,
    one table for all rows).
  - **Nodes:** the crossing neurons are split in one order per row, so the nodes of depth D share
    the rows `A_1..A_D` and differ in their sides only. On the inactive side (`z_j <= 0`, `y_j =
    0`) the neuron's factor is `e_j = -1 - (a / h) z_j`, on the active side (`z_j >= 0`, `y_j =
    z_j`) `e_j = ((1 - a) z_j - h) / h`. The row's own coefficient `d_j e_j` is replaced by that
    affine form of `z_j(e)`; the side (`sigma_j z_j(e) <= 0`) and the root's bound on that side
    (`z_j >= l_j` inactive, `z_j <= u_j` active) get multipliers `p_j, q_j >= 0`. The bound is the
    Lagrangian's minimum over the box of the factors: its constant minus the 1-norm
    of its coefficients, two products with the shared `(D, n)` rows per batch of nodes. The
    multipliers start at the parent's (0 for the new split) and take `affine_bab_polyak`
    supergradient steps of Polyak's size toward the margin, `eta = (margin + 1e-4 - value) /
    |g|^2` (the supergradient `g` is the constraints at the minimizing corner, projected at 0; the
    multipliers of the best value are kept), then `affine_bab_steps` steps by a line search on the
    concave piecewise linear value (`affine_bab_bisections` bisections between its first and last
    breakpoint, the lower end taken, so the value does not decrease). A Polyak step costs two
    products with the shared rows, a line search about thirty passes over the `(N, n)`
    coefficients: on tinyimagenet two Polyak steps bound 390 000 nodes per second (A100), one
    line-search step 180 000, with the same number of nodes. A side that no factor of the box
    reaches (`sigma_j c_j > |A_j|_1 + 1e-6`) is empty. Not a number counts as open.
  - **Search dtype (`affine_bab_search`, default on):** the steps run on a copy of the rows in
    the search `dtype` (float32), without the option in float64; either way only the nodes whose bound there exceeds the margin are
    evaluated again in float64 at the multipliers the steps ended at (clamped to `>= 0`), and
    only that float64 bound verifies a node. The others stay open. The steps only choose
    multipliers, which any values `>= 0` make sound.
  - **Order:** per neuron, the root with it alone split, each side's multiplier by the line
    search; the neuron whose worse side has the best bound first (a choice only).
  - **Search:** parts of one depth each, the last part's children first, at most
    `affine_bab_batch` nodes per bound (fewer if `crown_bab_memory_budget` asks; about twelve
    `(N, n)` float64 tensors per batch); the open nodes' bytes at most `relu_bab_frontier_bytes`,
    else the row is left open, as at the deadline or with every neuron split. Out of memory: the
    row goes to crown-bab's search (`affine_bab_oom`).
  - **Measured (dev seed 1001, A100):** tinyimagenet_2024 17 of 20 (crown-bab alone 15; the two
    more in 22 and 53 s), the cifar100_2024 tuning rows of 25 to 70 s in 10 to 12 s; safenlp_2024's
    two open rows of the first 40 in 3 s each (zonotack: unknown at 20 s); one more of
    challenging_certified_training_2026 (its root's CROWN bounds take most of the time there).
    Presets: these four.
  - **Soundness:** fix an input `x` of the interval. The root's bounds hold the true inputs `z_j(x)`
    of every layer, so with `e_i = (x_i - x_{0,i}) / r_i` and `e_j = (relu(z_j) - a_j z_j - h_j) /
    h_j` (in `[-1, 1]` by the line above) every layer's output is its line at `e`, hence every
    neuron's input and every output row equal their forms at this `e*` (induction over the layers;
    `priv_backward_lower`'s telescoping with one slope per neuron; sampled in `affine_forms`). For a
    node whose sides `x` is on, each replaced `e*_j` equals its affine form of `z_j(e*)` (the ReLU
    is exactly 0 or `z` on the side), so the substituted row equals the true row at `e*`; the
    constraints `sigma_j z_j(e*) <= 0` and `l_j <= z_j(e*) <= u_j` hold. So for any multipliers `>=
    0` the true row is at least the Lagrangian at `e*`, at least its minimum over `[-1, 1]^n` (weak
    duality; a factor that was replaced in the row but still occurs in other rows stays a box
    variable, which only relaxes). The steps and the order only choose multipliers and neurons. The
    two children of a node cover its inputs; an empty side has no input; unsat only when every
    leaf's bound exceeds `verified_margin`. Rounding: float64 nearest for the forms, as the backward
    bound; a node's value is lowered by `2 (n + D + 16)` ulps of the sizes of its terms (the
    constant's, the multipliers' times their offsets and rows' 1-norms, the row's), an allowance for
    the rounding of its sums and products, which grows with the multipliers (only the float64 value
    that decides; the search dtype's values choose multipliers and candidates and are not lowered,
    whose float32 ulps had hidden most candidates); the empty-side test has an absolute slack of
    `1e-6`. CORALean's `CrownNet.affineBab_verified` proves the search in directed rounding for an
    allowance and a slack of any size; that these sizes cover the rounding to nearest is not proven,
    and an absolute slack cannot for forms of any size.
- **fsb:** the neuron split heuristic filters `look_ahead_candidates` neurons by zono-norm-gradient,
  then splits the one whose worse child has the best backward bound (FSB's look-ahead).
- **dual-iter:** `conzonotope_bounding_method` `dual-iter` tightens only the interval of
  the inputs, which the refinement does not read (it rescales by the factor box), so it never
  decides; it is accepted and does the same as `fourier-motzkin`.

### Methods replaced in a run

Where a method of the options runs out of memory or time, or does not take the problem, another one
answers. That is sound, but not what was asked for, so the result says it: `fallbacks` lists what was
replaced, by what, why and how often (`NnFallback`; in Python dicts, in `run_instance.py`'s
statistics one text). The places are the table of `priv_fallbacks.cpp`, each with its count in the
statistics. A smaller batch or chunk is not listed: the method is the same.

### CORA's verify, step by step

| Step (CORA) | Sound? | Evidence | Here |
| --- | --- | --- | --- |
| zonotope propagation, `evaluateZonotopeBatch` | yes, in the reals | CORALean `SetBasedNet.forward`, `IsRelaxationOf` (errors bound `f(t) - m t` pointwise, which the extreme points give) | float64; the ReLU and Singh lines bit-exact with CORALean |
| interval center, slots | yes, in the reals | interval arithmetic of the errors without a slot | as CORA |
| check, Eq. 8 | yes | `Zonotope.inter_ineqs_eq_empty_of_row` | as CORA, with `verified_margin` |
| zonotack candidates, Eq. 9 | no claim (a candidate is checked) | `Zonotope.zonotackFactors`, CORA's sign | as CORA, checked by the confirm callback |
| unsafe inputs, Prop. 2 | yes, with pointwise errors | `SetBasedNet.encloseUnsafeInputs_outer` | as CORA, the offset plus `verified_margin` |
| Fourier-Motzkin, Prop. 3 and App. D | yes | `ConZonotope.fourierMotzkinBounds_outer`, `fourierMotzkinIter_outer` | CORA's order, or CORALean's (bit-exact) |
| rescaling, `aux_scaleAndOffsetZonotope` | yes | the factors' box holds every feasible factor | as CORA |
| input and neuron splits | yes (the pieces cover the factor box) | `SetBasedNet.verify_sound` for any covering split | as CORA |
| ReLU rows `ReLU(x) >= 0`, `>= x` | yes (the true factors satisfy them) | not formalized | as CORA |
| split and ReLU rows in later refinement iterations | **no** | the rows hold the error factors of the first propagation; the next propagations put new error factors under the same indices | repaired (always): after every iteration the rows keep the input factors, the error factors' share moves into the offsets |
| dummy splits counted as verified (`isDummySplit`) | **no** | a set without an unstable neuron is not verified by having none; the flags are also tiled (`repmat`) over children ordered by `repelem` | repaired (always): the duplicate child is dropped, the other is refined |
| a neuron split's bound under an interval center | **no** | the split hyperplane is at the interval's middle, so `x >= 0` does not follow on the child | CORA remembers the side as it is. Here, by default (`remember_point_splits_only`), a side is remembered at a point center only; without the option also under an interval center, the split's rows raised by the neuron's error radius. Both are sound: CORALean's `ReluLayer.hold_chainReal`, for whichever splits are remembered. A later child whose box lies wholly beyond a side it holds contains no input of its own: the check drops it as empty (the side's row `a beta <= e` has `e + sum abs(a) < 0`; CORALean's `SetBasedNet.dropEmpty_keepsReached`), counted in `beyond_side_sets` |
| single precision on the GPU | **no** (no rounding control) | CORA's `verify.m` casts to `single` | float64 bounds and `verified_margin`; the float64 re-check of the leaves is Phase 2 |

Beyond CORA (Phase 2), every step sound for any choice it optimizes:

| Step | Sound? | Evidence | Here |
| --- | --- | --- | --- |
| ReLU slope `alpha` in `[0, 1]` (`zonotope-alpha`) | yes, in the reals | `relu(x) - a x` lies in `[0, max(-a l, (1 - a) u)]` on `[l, u]` for `a` in `[0, 1]` (convex, 0 at 0); CORALean `SetBasedNet.crownBounding_keepsReached` for ReLU networks, in directed rounding, at every slope | every iteration's bound is a bound; a polytope excluded once stays excluded |
| alpha-CROWN slopes (`alpha_method` `crown`) | yes, in the reals | any lower slope in `[0, 1]` through 0 bounds a crossing ReLU from below; every step's bound is a bound, the best is kept; CORALean `SetBasedNet.crownBounding_keepsReached` for ReLU networks, in directed rounding, at every slope | float64, `verified_margin`, the clamped bounds of the zonotope |
| CROWN backward bound (`backward_bound`) | yes, in the reals | the chord above and a slope in `[0, 1]` through 0 below a crossing ReLU; the zonotope line's parallels for sigmoid/tanh; CORALean `CrownNet.backwardBound_le` for ReLU networks, in directed rounding; for the other activations not formalized | float64, `verified_margin`, the clamped bounds of the zonotope |
| dual certificate (`dual_certificate`) | yes, for any `lambda >= 0` | weak duality: `w^T beta >= w^T beta + lambda^T (C beta - d)` on the feasible factors, whose least value over the box is `-\|w + C^T lambda\|_1 - lambda^T d`; the rows hold the true factors (splits on the clamped bounds, the ReLU faces with `dr` at its worst); not formalized | the bound of the best `lambda`, evaluated again in float64, and never below the zonotope's (`lambda = 0`) |
| FSB look-ahead (`fsb`) | no claim (it only picks the neuron) | the children are as for any neuron split | the backward bound of both children, the other bounds held |

`tests/nn/neural_network/test_neural_network_verify_witness.cpp` runs 60 random 2-input ReLU networks
whose properties have unsafe inputs: no verdict is `unsat`, on every backend and with both values of
`remember_point_splits_only`.

## Counterexamples and their check

`cora.nn.counterexample.check_counterexample` replays a counterexample as the VNN-COMP 2026 scoring does
(`vnncomp2026_results/SCORING`, files `counterexamples.py`, `counterexamples_v2.py`, `vnnlib_v1.py`,
`settings.py`). Its rules:

- **Versions:** onnxruntime 1.26.0, onnx 1.21.0 and vnnlib 1.0.2 (`scripts/requirements-vnncomp.txt`),
  on the CPU execution provider. The 1.0 session has 12 intra and 12 inter threads; the 2.0 session has
  the default threads. Neither uses the CPU memory arena.
- **Outputs:** the written outputs are ignored. The input is parsed as float64 and cast to the ONNX input
  type (float32), and onnxruntime computes the output from it.
- **Input check:** `CORRECT` when the input lies in the interval with tolerance 0, and
  `CORRECT_UP_TO_TOLERANCE` within `COUNTEREXAMPLE_ATOL = 1e-4`. The scoring credits the latter but
  does not let it establish `sat`.
- **Output check:** tolerance 0 (`output_tol = 0.0`; `IGNORE_CE_Y`).
- **Dtypes:** NumPy 2 compares a float32 scalar with a Python float in float32. In VNN-LIB 1.0 the input
  bounds are therefore compared in float32 and the rows `A·y` in float64. In 2.0 every comparison is
  in the variables' float32.
- **When a sat counts:** our `sat` is written only for a `CORRECT` check that is also robust (below).

**Robust witnesses.** onnxruntime's float32 outputs depend on the CPU's kernels (AVX-512 or AVX2,
fused graphs or not), so a witness within a few roundings of a face of its polytope can be `CORRECT`
on one machine and `spec_not_violated` on the scorer's (soundnessbench_2026: witnesses 1.5e-7 and
4e-10 deep failed on another CPU). `cora.nn.counterexample.RobustWitness` checks a `CORRECT` witness of a
polytope property (VNN-LIB 1.0, or 2.0 of one network) once more, on the input as written (its
decimals parsed back), in three replays: onnxruntime with all graph optimizations (the scoring's
session, whose outputs are written), onnxruntime without any (`ORT_DISABLE_ALL`), and the network in
float64 (`OnnxNetwork`); an int8 graph in a fourth, onnxruntime as the scorer's AVX2 CPU computes
it (`cora.nn.quantized_replay`, above), every row there with `need_i`, `ROBUST_TAU s_i` at least.
The input must lie in a case's interval with tolerance 0 and one polytope of that case must hold in
all three, every row with the margin `A_i y - b_i <= -need_i`:

- `need_i = max(ROBUST_TAU s_i, ROBUST_SPREAD spread_i)`, `s_i = max(1, |A_i| |y|)` the size of the
  row's terms, `spread_i` the largest difference of a float32 replay's row from the float64 one;
- `ROBUST_SPREAD = 4`: 4 times the network's own float32 error (up to 8e-7 of `s_i` on soundnessbench_2026,
  1.7e-4 on ml4acopf_2024);
- `ROBUST_TAU = 1e-7`: a floor of about one float32 rounding of the row's terms, where the replays
  happen to agree;
- a row with one value in all three replays (no rounding: sat_relu's 0/1 values, a ReLU's 0) needs no
  margin.

Of one run's 1175 sat witnesses of polytope properties, this rejects 15, all of soundnessbench_2026
(of 42; its planted unsafe sets are at most about 1e-5 deep), among them the two that failed on
another CPU. A floor of `1e-6` would reject 22, `1e-5` 41. A witness
short of the margin gets a quick repair (`RobustWitness.repair`): at most 40 steps of projected
gradient descent from it in the float64 network, on the hinge of the rows short of twice their need,
inside the interval one float32 rounding off its faces, within 5% of the time left and 5% of the
instance's time for all repairs. A repaired witness that passes the check again (and the scoring's
check) is written in place of the attack's; otherwise the candidate is dropped and the search goes
on, its next `CORRECT` candidate checked the same way, `unknown` at the deadline. A robust witness is
written as before, byte for byte. Properties of several networks or nonlinear ones keep their own
checks.

`write_counterexample` writes VNN-LIB 1.0 (`((X_i v) … (Y_j v))`) or 2.0 (a `X float32 [1, 5]` header
per variable, one value per line). Every value is the shortest decimal that parses back to the same float32.

## Instances

**Rule:** all development and tuning use our own dev sets. The official 2026 instances and their score
come only at the very end.

- **Generation:** `examples/vnncomp/make_dev_set.py <benchmark> --seed S --out DIR` runs the benchmark's
  own `generate_properties.py`, from the source commit that the 2026 benchmark repository names, with
  our seed. It writes VNN-COMP's layout in 1.0 and in 2.0 (`to_vnnlib2`), a `manifest.json` (seed,
  source, method, the number of instances identical to official ones) and, where the generator knows
  the verdicts (sat_relu), an `expected.csv`.
- **Where a generator does not help:**
  - acasxu's generator is deterministic, so its instances get random sub-intervals of the official
    properties;
  - cctsdb_yolo's generator is not public (the 2023 repository holds only the instances), so its
    instances get random sub-intervals of the official properties' free inputs (the patch position;
    the image stays fixed);
  - dist_shift's generator is not public. Its structure is reconstructed from the official files: an
    MNIST test image, the prior's latent mean ± 0.13 standard deviations, unsafe if the runner-up
    class reaches the top class.
- **Generator environments:** `--python` picks the Python of a generator, and the manifest records it.
  sat_relu needs a torch whose ONNX exporter writes the weights inline (torch 2.4; 2.15 writes external
  data files). safenlp needs NumPy < 1.25 (Python 3.10), because it compares an array with `[]`.
  cifar100_2024 and tinyimagenet_2024 need torch < 2.6 (e.g. 2.4.1 with NumPy < 2): their datasets
  are pickles holding NumPy scalars, which `torch.load`'s `weights_only` default refuses since 2.6.
  make_dev_set itself runs in a Python with NumPy and the built `cora` package
  (`PYTHONPATH=build/python`), which writes the VNN-LIB 2.0 form; that need not be the `--python`.
  linearizenn needs h5py.
  collins_aerospace, smart_turn and yolo run in `genvenv-vision` (torch 2.4.1, torchvision, onnx,
  onnxruntime, OpenCV, librosa, av, transformers). collins_aerospace's repository ships no network,
  so make_dev_set takes the official one; the seed draws the images and intervals. smart_turn's
  network has two inputs (audio and video) and the benchmark exists only in VNN-LIB 2.0: its set has
  a `2.0/` folder only, and the seed draws 50 of the repository's 100 example clips (with repeats).
  relusplitter's `generate_properties.py` installs uv by `curl | sh` and a CUDA torch, so
  make_dev_set runs its `scripts/gen_props.py` in our venv with CPU torch instead. It needs
  auto_LiRPA (`git submodule update --init` in the source; install.sh's one-line patch is applied to
  the copy), and beartype from `--libs` (`genlibs/relusplitter_2026`, outside the venv: torch 2.4's
  ONNX exporter type-checks with an installed beartype and fails). Its node names carry random ids,
  so a seed gives the same weights and properties, not the same bytes. vit's generator shuffles each
  model's pool of CIFAR-10 images (242 for ibp_3_3_8, 4847 for pgd_2_3_16) and takes 100 of each, so
  about 40 of a seed's 200 are official ones, left out. vggnet16 preprocesses its ImageNet images
  with mxnet 1.9, which needs NumPy < 1.24 (`genvenv-vgg`, Python 3.10; its generator pip-installs
  mxnet into any Python that lacks it). Its 528 MB VGG16 comes from the ONNX model zoo once, into
  the cache (`--cache`). challenging_certified_training's generator downloads its six networks from
  a password-protected share (the password is in its source). make_dev_set decompresses the three
  that the 2026 benchmark repository ships, identical to the share's; the generator fetches the
  three wide ones. Only the sampled CIFAR-10 and TinyImageNet test images are new. tllverifybench's
  generator draws each network's output threshold from NumPy's global generator, which it never
  seeds; make_dev_set seeds it with the seed (the networks are the official ones). nn4sys runs its
  three generators (video streaming, learned index, cardinality) with the seed. ml4acopf's generator
  perturbs each bus' loads with the seed (69 instances per seed).
- **Data:** networks and instances stay outside the repository (e.g. `~/vnncomp/dev_sets`).
- **Releases:** `examples/vnncomp/freeze_dev_sets.py DIR --write --release v1` writes the release's
  `MANIFEST.json`: per benchmark and seed the instances, the official ones left out, the source
  commit, the method, the known nondeterminism and the sha256 of every file; `--verify` checks a copy
  against it. Both refuse absolute, dangling or escaping links, work folders and logs. A release is
  read-only; a change becomes the next release in a new directory. The subset safenlp_2024_sub
  (every fourth instance of safenlp) links its networks and properties relatively.

## Running

- **Harness:** `examples/vnncomp/install_tool.sh`, `prepare_instance.sh` and `run_instance.sh` are VNN-COMP's
  tool interface (`examples/vnncomp/README.md` shows the steps). `run_instance.py` writes the result file and
  `RESULT.stats.json`.
- **Runner:** `examples/vnncomp/run_dev_set.py DIR --out results.csv` runs a dev set as
  `run_single_instance.sh` does. Its CSV has the scoring's six columns, then ours.
- **Scoring:** `examples/vnncomp/score.py results.csv --expected DIR/expected.csv` scores the CSV with the
  2026 rules for one tool:
  - +10 for a correct `holds` or `violated`;
  - −150 for an incorrect one, or for a missing or failing counterexample;
  - solves over the timeout count as timeouts;
  - no normalization to a best tool.

## The oracle

Bit for bit on the lean backend against the CORALean oracle at dtype nearest
(`tests/global/oracle/test_lean_nn_verify.cpp`):
- the batched zonotope with an error generator per neuron and a point center, member by member, for
  ReLU, sigmoid and tanh at `poly_method` `singh`, against `neuralNetwork.evaluate`;
- Fourier-Motzkin in CORALean's order against `conZonotope.fourierMotzkinBounds`
  (`lean::fourier_motzkin_bounds`);
- a whole verify of an ACAS Xu-sized network on lean (`unsat` after splits), and the sets of its first
  batch: the output zonotope and the factor system of Prop. 2.

**The VNN-COMP presets with a proven verdict** (acasxu, tllverifybench, sat_relu, safenlp,
malbeware, collins_rul_cnn, metaroom in `test_lean_nn_verify_presets.cpp`; cora, relusplitter,
challenging_certified, cifar100, tinyimagenet, yolo, linearizenn, cersyve in
`test_lean_nn_verify_splits.cpp`): whole runs of verify at the preset's options on dense,
convolution and residual networks with ReLU and max pooling against
`neuralNetwork.verifyZonotack`, `verifyCrownBab` and `verifyReluBab`. The oracle takes CORA.cpp's
choices of splits and ReLU rows and, for steps in the search dtype, the slopes and multipliers
they ended at (relu-bab: the order of the splits and each node's multipliers): CORALean proves the
verdict for any of them. An `unsat` comes from float64 alone: the check's bounds
(`ConZonotopeBounding::prepare` builds its net from the float64 network and intervals), crown-bab's
last evaluation at its best slopes and multipliers (`CrownBab::bound`), affine-bab's (`aux_bound`)
and relu-bab's certificate (`priv_dual_lower_phases`); float32 only proposes.

The order of operations is CORALean's: the bias is added before a layer's residuals; a neuron held
by a remembered split has the line `x` or `0`, competes for no error slot, and the split's rows are
raised by the input's error radius; on lean a transposed convolution sums like its dense matrix,
by output channel, row and column. Without a theorem: the check's dual certificate and relu-bab's
Farkas and root slope steps (`priv_verify_dual.cpp`) and the mixes of the product planes
(`priv_crown_planes.cpp`: any mix is sound). Compared bit for bit with a proven definition: the planes of product layers
(`priv_product_planes.cpp`, `productSetPlane`) and a softmax's upper line (`priv_softmax_line.cpp`,
`softmaxUpperLine`) in `test_lean_nn_backward_lines`; the lean root check
(`priv_verify_lean_root.cpp`, `GraphNet.rootSafe`) in `test_lean_nn_lean_root`; the floor's line
(`floorRelaxation`), the sigmoid's and tanh's line of `poly_method` "bounds" (`priv_bounds_line.cpp`,
`sigmoidSecantRelaxation` and `tanhSecantRelaxation`) and the other activations' lines through
`priv_other_line` in `test_lean_nn_zono_lines`.

The gaps are in `docs/oracle-requests.md` ("Latent-space verify").
