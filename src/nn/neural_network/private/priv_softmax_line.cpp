// priv_softmax_line - the upper line of a softmax in the backward pass
//
// p_i = 1 / s_i with y = -log s_i is exp(y), below its chord over the sums' range; the log of a sum
// of exponentials lies above its tangent at the middle of the inputs' box. Both are widened by the
// rounding of their terms (docs/nn_verification.md).
//
// Syntax:
//           SoftmaxLine line = priv_softmax_line(net, k, lc, uc, ld, ud);
//
// Inputs:
//           net - the network
//           k - the layer of the sums
//           lc - the lower bounds of the sums (B, m)
//           uc - their upper bounds (B, m)
//           ld - the lower bounds of the inputs of the exponentials (B, n)
//           ud - their upper bounds (B, n)
//
// Outputs:
//           line - the offset and the slope of the upper line, and where it holds
//
// See also: priv_zono_batch.h, priv_zono_batch.cpp

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA has no line of a softmax
// CORA.cpp: coracpp/neuralNetwork/softmax_upper_line

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <cstddef>

namespace cora::nn {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The chord of exp over -log s at the tangent of the log-sum-exp.
SoftmaxLine aux_softmax_line(const ZonoNet &net, std::size_t k, const Tensor &lc, const Tensor &uc,
                             const Tensor &ld, const Tensor &ud) {
    const double eps = machine_eps(lc.dtype());
    const Tensor zero = lc.zeros_like(), one = lc.ones_like();
    // the sums' range, y = -log s in [ylo, yhi] (a sum at most 0: none)
    const Tensor pos = lc.greater(zero).multiply(lc.isfinite()).multiply(uc.isfinite());
    const Tensor l = Tensor::where(pos, lc, one), u = Tensor::where(pos, uc.maximum(l), one);
    const Tensor ylo = u.log().negative(), yhi = l.log().negative();
    const Tensor plo = one.divide(u), phi = one.divide(l), width = yhi - ylo;
    // the chord's slope c >= 0 (1 / l on a point; any c >= 0 holds with the offset below)
    const Tensor wide = width.greater(phi.abs().maximum(1.0) * (16.0 * eps));
    const Tensor c =
        Tensor::where(wide, (phi - plo).divide(Tensor::where(wide, width, one)), phi).maximum(zero);
    // the offset at both ends (exp is convex: then above it between them), widened by 16 ulps
    const Tensor a = (plo - c.multiply(ylo)).maximum(phi - c.multiply(yhi)) +
                     (phi + c.multiply(ylo.abs() + yhi.abs())) * (16.0 * eps);
    // the log-sum-exp at d0: log S0, and S0's weighted d0 and half widths (sum_t w_t |d_t - d0_t|)
    const Tensor d0 = (ld + ud) * 0.5, e0 = d0.exp();
    const Tensor S0 = net.map(k, e0) + net.b[k];
    const Tensor good = pos.multiply(S0.greater(zero)).multiply(S0.isfinite());
    const Tensor S = Tensor::where(good, S0, one);
    const Tensor lse = S.log(), wd = net.map(k, e0.multiply(d0)).divide(S),
                 hw = net.map(k, e0.multiply((ud - ld) * 0.5)).divide(S);
    // a_i - c_i (lse - wd), widened by the rounding of the sums, the log and the weights
    const double terms = double(net.maps[k].inputs() + 4) * 4.0 * eps;
    const Tensor off =
        a - c.multiply(lse - wd) + c.multiply(lse.abs() + wd.abs() + hw + 1.0) * terms;
    const Tensor ok = good.multiply(off.isfinite()).multiply(hw.isfinite());
    return {ok, Tensor::where(ok, off, zero), Tensor::where(ok, c.divide(S), zero), e0};
}

} // namespace


// ===========================================  MAIN  =========================================== //

SoftmaxLine priv_softmax_line(const ZonoNet &net, std::size_t k, const Tensor &lc, const Tensor &uc,
                              const Tensor &ld, const Tensor &ud) {
    // 1. the line of the sums' log
    return aux_softmax_line(net, k, lc, uc, ld, ud);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
