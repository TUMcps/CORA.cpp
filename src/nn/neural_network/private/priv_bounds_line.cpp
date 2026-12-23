// priv_bounds_line - the line of the sigmoid and tanh by the extreme points
//
// The poly_method "bounds": the slope is the secant's on [l, u] (the derivative on a point), and
// f(x) - m x is extreme at the ends or where f'(x) = m; offset and radius are the middle and half
// of its range over those points. With the derivatives of the line in l and u for the reverse pass.
//
// Syntax:
//           PrivLine line = priv_bounds_line(activation, l, u);
//           LineJacobian jac = priv_bounds_jacobian(activation, l, u);
//
// Inputs:
//           activation - the sigmoid or tanh
//           l - the lower bounds of the inputs (B, n)
//           u - their upper bounds (B, n)
//
// Outputs:
//           line - the slope, the offset and the radius
//           jac - their derivatives in l and u
//
// See also: priv_zono_batch.h, priv_zono_lines.cpp

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA fits its polynomials by samples and bounds the error by extreme points
// CORA.cpp: coracpp/neuralNetwork/zono_bounds_line

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <limits>
#include <utility>

namespace cora::nn {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// The activation at the points (evaluate.cpp's).
Tensor aux_apply(Activation activation, const Tensor &x) { return priv_apply(activation, x); }

/// The derivative of the activation at the points as a slope (priv_derivative).
Tensor aux_derivative(Activation activation, const Tensor &x) {
    return priv_derivative(activation, x);
}

/// The points where f'(x) = m: +-2 atanh sqrt(1 - 4 m) for the
/// sigmoid, +-atanh sqrt(1 - m) for tanh, the slope clamped into the range of f'.
Tensor aux_extreme_point(Activation activation, const Tensor &m) {
    const double eps = machine_eps(m.dtype());
    if (activation == Activation::sigmoid) {
        return (1.0 - m.minimum(0.25) * 4.0).maximum(0.0).sqrt().atanh() * 2.0;
    }
    return (1.0 - m.maximum(eps).minimum(1.0)).maximum(0.0).sqrt().atanh();
}


// The line ----------------------------------------------------------------------------------------

/// The poly_method "bounds": the secant slope and the least and largest
/// f(x) - m x over the extreme points inside [l, u] and the ends; that range's middle and radius.
PrivLine aux_bounds_line(Activation activation, const Tensor &l, const Tensor &u) {
    const auto f = [&](const Tensor &x) { return aux_apply(activation, x); };
    const Tensor width = u - l, center = (u + l) * 0.5;
    const double eps = machine_eps(l.dtype());
    const Tensor equal = width.less_equal(center.abs().maximum(1.0) * eps);
    const Tensor one = l.ones_like();
    const Tensor m = Tensor::where(equal, aux_derivative(activation, center),
                                   (f(u) - f(l)).divide(Tensor::where(equal, one, width)));
    // f(x) - m x is stationary in xu: its root stays out of autograd
    const Tensor xu = aux_extreme_point(activation, m).detach();
    // the least and the largest f(x) - m x over the candidates inside [l, u], the four at once
    const Tensor X = Tensor::stack({xu.negative(), xu, l, u}, 0);
    const Tensor D = f(X) - m.multiply(X);
    const Tensor inside = X.greater_equal(l).multiply(X.less_equal(u));
    const Tensor lo = Tensor::where(inside, D, D.full_like(D.shape(), kInf)).min(0);
    const Tensor hi = Tensor::where(inside, D, D.full_like(D.shape(), -kInf)).max(0);
    return {m, (hi + lo) * 0.5, (hi - lo) * 0.5};
}


// Its derivatives ---------------------------------------------------------------------------------

/// The "bounds" line: m the secant (f'(c) on a point), lo and hi the least and largest f(x) - m
/// x over the candidates; at an extreme point d/dm = -x (f'(x) = m), at an end also f'(x) - m.
LineJacobian aux_bounds_jacobian(Activation activation, const Tensor &l, const Tensor &u) {
    const auto f = [&](const Tensor &x) { return aux_apply(activation, x); };
    const Tensor width = u - l, center = (u + l) * 0.5, zero = l.zeros_like(), one = l.ones_like();
    const double eps = machine_eps(l.dtype());
    const Tensor equal = width.less_equal(center.abs().maximum(1.0) * eps);
    const Tensor w = Tensor::where(equal, one, width);
    // the slope and its derivatives in l and u
    const Tensor dl = priv_derivatives(activation, l).first;
    const Tensor du = priv_derivatives(activation, u).first;
    const Tensor half_dd = priv_derivatives(activation, center).second * 0.5;
    const Tensor m =
        Tensor::where(equal, priv_derivatives(activation, center).first, (f(u) - f(l)).divide(w));
    const Tensor m_l = Tensor::where(equal, half_dd, (m - dl).divide(w));
    const Tensor m_u = Tensor::where(equal, half_dd, (du - m).divide(w));
    const Tensor xu = aux_extreme_point(activation, m);
    // the least and the largest candidate, with its x and its direct derivatives
    Tensor lo = l.full_like(l.shape(), kInf), hi = l.full_like(l.shape(), -kInf);
    Tensor lo_x = zero, hi_x = zero, lo_dl = zero, lo_du = zero, hi_dl = zero, hi_du = zero;
    const Tensor cands[] = {xu.negative(), xu, l, u};
    for (int i = 0; i < 4; ++i) {
        // f(x) - m x at the candidate, kept where it is inside [l, u] and the least or largest
        const Tensor &x = cands[i];
        const Tensor d = f(x) - m.multiply(x);
        const Tensor inside = x.greater_equal(l).multiply(x.less_equal(u));
        const Tensor dir_l = i == 2 ? dl - m : zero, dir_u = i == 3 ? du - m : zero;
        const Tensor below = inside.multiply(d.less(lo)), above = inside.multiply(d.greater(hi));
        lo = Tensor::where(below, d, lo);
        lo_x = Tensor::where(below, x, lo_x);
        lo_dl = Tensor::where(below, dir_l, lo_dl);
        lo_du = Tensor::where(below, dir_u, lo_du);
        hi = Tensor::where(above, d, hi);
        hi_x = Tensor::where(above, x, hi_x);
        hi_dl = Tensor::where(above, dir_l, hi_dl);
        hi_du = Tensor::where(above, dir_u, hi_du);
    }
    // the chain through m, then the offset and radius are the middle and half of [lo, hi]
    const Tensor lo_l = lo_dl - lo_x.multiply(m_l), lo_u = lo_du - lo_x.multiply(m_u);
    const Tensor hi_l = hi_dl - hi_x.multiply(m_l), hi_u = hi_du - hi_x.multiply(m_u);
    return {m_l,
            m_u,
            (hi_l + lo_l) * 0.5,
            (hi_u + lo_u) * 0.5,
            (hi_l - lo_l) * 0.5,
            (hi_u - lo_u) * 0.5};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> priv_derivatives(Activation activation, const Tensor &x) {
    // 1. the sigmoid s: s (1 - s), then times 1 - 2 s
    if (activation == Activation::sigmoid) {
        const Tensor s = x.sigmoid(), d = s.multiply(1.0 - s);
        return {d, d.multiply(1.0 - s * 2.0)};
    }

    // 2. tanh t: 1 - t^2, then times -2 t
    const Tensor t = x.tanh(), d = 1.0 - t.square();
    return {d, d.multiply(t) * -2.0};
}

PrivLine priv_bounds_line(Activation activation, const Tensor &l, const Tensor &u) {
    // 1. the secant's line, by the extreme points
    return aux_bounds_line(activation, l, u);
}

LineJacobian priv_bounds_jacobian(Activation activation, const Tensor &l, const Tensor &u) {
    // 1. its derivatives in l and u
    return aux_bounds_jacobian(activation, l, u);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
