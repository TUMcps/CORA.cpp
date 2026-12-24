// priv_bounds_line - the line of the sigmoid and tanh by the secant and the extremum
//
// The poly_method "bounds" of the sigmoid s: the slope m is the secant's on [l, u], clamped into
// s(l) s(-u) <= s'(x) <= s(u) s(-l) (on a point the lower end); s(x) - m x is extreme at the ends
// or where s'(x) = m, offset and radius are the middle and half of its range, and the radius grows
// by (1 + |m| max(|l|, |u|)) 16 eps for the rounding. tanh x = 2 s(2 x) - 1 takes the sigmoid's
// line on [2 l, 2 u]. Its derivatives in l and
// u are in priv_zono_line_jacobians.cpp.
//
// Syntax:
//           PrivLine line = priv_bounds_line(activation, l, u);
//
// Inputs:
//           activation - the sigmoid or tanh
//           l - the lower bounds of the inputs (B, n)
//           u - their upper bounds (B, n)
//
// Outputs:
//           line - the slope, the offset and the radius
//
// See also: priv_bounds_line.h, priv_zono_batch.h, priv_zono_lines.cpp

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       22-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA fits its polynomials by samples and bounds the error by extreme points
// CORA.cpp: coracpp/neuralNetwork/zono_bounds_line
// CORALean: NN/Layers/Theorems/SigmoidSecantRelaxationEncloses.lean,
// CORALean: TanhSecantRelaxationEncloses.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "nn/neural_network/private/priv_bounds_line.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_zono_batch.h"

namespace cora::nn {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The line ----------------------------------------------------------------------------------------

/// The sigmoid's line at the slope: the extremum's offset and radius, the rounding's share.
PrivLine aux_sigmoid_line(const SigmoidSlope &s, const Tensor &l, const Tensor &u) {
    const PrivLine line = priv_sigmoid_line(s.m, l, u);
    const Tensor share =
        (1.0 + s.m.abs().multiply(l.abs().maximum(u.abs()))) * priv_sigmoid_rounding(l);
    return {s.m, line.offset, line.radius + share};
}

/// tanh's line of the sigmoid's at the doubled range: the slope times 4, offset and radius times 2.
PrivLine aux_tanh_line(const PrivLine &s) {
    const Tensor two = s.slope + s.slope;
    return {two + two, (s.offset + s.offset) + (-1.0), s.radius + s.radius};
}

} // namespace


// ===========================================  MAIN  =========================================== //

double priv_sigmoid_rounding(const Tensor &x) {
    // 1. 16 eps (2^-48 in float64)
    return 16.0 * machine_eps(x.dtype());
}

SigmoidSlope priv_sigmoid_slope(const Tensor &l, const Tensor &u) {
    // 1. s(-x) from above is 1 / (1 + exp x), and s(x) from below 1 less that: two exps in all
    const Tensor mirror_l = priv_sigmoid_upper(l.negative()), at_u = priv_sigmoid_upper(u);
    const Tensor at_l = 1.0 - mirror_l, mirror_u = 1.0 - at_u;

    // 2. the bracket of the derivative
    const Tensor low = at_l.maximum(0.0).multiply(mirror_u.maximum(0.0));
    const Tensor high = at_u.multiply(mirror_l);

    // 3. the secant where l < u
    const Tensor open = l.less(u), width = Tensor::where(open, u - l, l.ones_like());
    const Tensor secant = (at_u - at_l).divide(width);

    // 4. max(low, min(high, secant)) there
    const Tensor above = open.multiply(secant.greater(high)).multiply(low.less(high));
    const Tensor inside = open.multiply(secant.greater_equal(low)).multiply(1.0 - above);
    const Tensor m = Tensor::where(open, low.maximum(high.minimum(secant)), low);

    // 5. the slope with its masks and the sigmoid at the ends
    return {m, inside, above, width, at_l, at_u, mirror_l, mirror_u};
}

PrivLine priv_bounds_line(Activation activation, const Tensor &l, const Tensor &u) {
    // 1. the range of the sigmoid: doubled for tanh; outside autograd's graph
    const bool tanh = activation == Activation::tanh;
    const Tensor l0 = l.detach(), u0 = u.detach();
    const Tensor a = tanh ? l0 + l0 : l0, b = tanh ? u0 + u0 : u0;

    // 2. the sigmoid's line at the clamped secant
    const SigmoidSlope s = priv_sigmoid_slope(a, b);
    const PrivLine sigmoid = aux_sigmoid_line(s, a, b);

    // 3. tanh's from it
    const PrivLine line = tanh ? aux_tanh_line(sigmoid) : sigmoid;

    // 4. for autograd the derivatives by hand: finite, and a graph of few nodes
    return l.requires_grad() || u.requires_grad()
               ? priv_attach_line(line, priv_slope_jacobian(tanh, s, a, b), l, u)
               : line;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
