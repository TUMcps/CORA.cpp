// activation_lines - the lines of softplus, root and inverse square root over a neuron's range
//
// The three functions are monotone with a monotone derivative, so a line y in slope x + offset
// +- radius needs no search: f(x) - slope x is convex (softplus, inv_sqrt_root) or concave (root)
// at every slope, its extremes are at the ends and at the one point where f' = slope. That inner
// extremum is taken in closed form, not as f at a rounded stationary point: -(m log m) - t log t
// (t = 1 - m) for softplus, 1 / (4 m) for root, (3/2) c with c = (-2 m)^(1/3) for inv_sqrt_root.
// The slope is Singh's (the smaller derivative at an end) or the regression slope; both take the
// same band. softplus log(1 + e^x) is convex and rising (f' = sigmoid), root sqrt(x) concave and
// rising on x >= 0, inv_sqrt_root sqrt(1 / x) convex and falling on x > 0. The error is the
// closed-form band, never sampled; the derivative of root is 1 / (2 sqrt(x)), not sqrt(x) / 2
// (docs/cora-differences.md). Raises Error::wrong_value for another activation and
// Error::out_of_domain if a lower end is below 0 for root or not above 0 for inv_sqrt_root.
//
// Syntax:
//           activation_lines() - the lines of softplus, root and inv_sqrt_root, e.g.
//           line = priv_monotone_line(activation, l, u, regression);
//           m = priv_regression_slope(l, u, middle);
//
// Inputs:
//           activation - the function of the layer:
//             softplus        log(1 + e^x), convex and rising
//             root            sqrt(x) on x >= 0, concave and rising
//             inv_sqrt_root   1 / sqrt(x) on x > 0, convex and falling
//           l - the lower ends of the neurons' ranges (n)
//           u - the upper ends of the neurons' ranges (n), l <= u
//           regression - whether the slope is that of the least-squares fit (default) or Singh's
//           middle - the function whose values at 20 equidistant points of [l, u] are fitted
//
// Outputs:
//           line - slope, offset and radius per neuron, each (n)
//           m - the slope of the least-squares fit (n)
//
// See also: cora/nn/neural_network/neural_network.h, evaluate.cpp
//
// References:
//    [1] G. Singh, T. Gehr, M. Mirman, M. Puschel, M. Vechev. "Fast and effective robustness
//        certification", NeurIPS 2018.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nonlinear/nnSoftPlusLayer.m
// CORA: nn/layers/nonlinear/nnRootLayer.m
// CORA: nn/layers/nonlinear/nnInvSqrtRootLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/options/activation.h"
#include "nn/neural_network/private/priv_layers.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The functions -----------------------------------------------------------------------------------

/// The function and its derivative.
struct Monotone {
    std::function<Tensor(const Tensor &)> f, derivative;
};

/// softplus log(1 + e^x): f' = 1 / (e^(-x) + 1).
Monotone aux_softplus() {
    return {[](const Tensor &x) { return (x.ones_like() + x.exp()).log(); },
            [](const Tensor &x) { return x.ones_like().divide(x.negative().exp() + 1.0); }};
}

/// sqrt x: f' = 1 / (2 sqrt x).
Monotone aux_root() {
    return {[](const Tensor &x) { return x.sqrt(); },
            [](const Tensor &x) {
                // a point range at 0 has no tangent: the slope 0
                const Tensor zero = x.zeros_like();
                return Tensor::where(x.greater(zero), x.ones_like().divide(x.sqrt()) * 0.5, zero);
            }};
}

/// sqrt(1 / x): f' = -1 / (2 x^(3/2)).
Monotone aux_inv_sqrt() {
    return {[](const Tensor &x) { return x.ones_like().divide(x).sqrt(); },
            [](const Tensor &x) {
                return x.ones_like().divide(x.square().multiply(x).sqrt()).negative() * 0.5;
            }};
}

Monotone aux_function(Activation a) {
    if (a == Activation::softplus) {
        return aux_softplus();
    }
    if (a == Activation::root) {
        return aux_root();
    }
    return aux_inv_sqrt();
}


// The inner extremum ------------------------------------------------------------------------------

/// The band [lo, hi] of f(x) - m x from the ends' band: the closed-form minimum (convex) or maximum
/// (concave) at f'(x) = m folded in where that point exists; elsewhere a harmless slope stands in
/// for m, so that no NaN is computed.
std::pair<Tensor, Tensor> aux_band(Activation a, const Tensor &m, const Tensor &lo,
                                   const Tensor &hi) {
    const Tensor zero = m.zeros_like(), one = m.ones_like();
    if (a == Activation::softplus) {
        // 0 < m < 1: at x = log(m / (1 - m)) the minimum -(m log m) - t log t, t = 1 - m
        const Tensor exists = m.greater(zero).multiply(m.less(one));
        const Tensor s = Tensor::where(exists, m, one * 0.5), t = one - s;
        const Tensor inner = s.multiply(s.log()).negative() - t.multiply(t.log());
        return {Tensor::where(exists, lo.minimum(inner), lo), hi};
    }
    if (a == Activation::root) {
        // m > 0: at x = 1 / (4 m^2) the maximum 1 / (4 m)
        const Tensor exists = m.greater(zero);
        const Tensor inner = one.divide(Tensor::where(exists, m, one)) * 0.5 * 0.5;
        return {lo, Tensor::where(exists, hi.maximum(inner), hi)};
    }
    // m < 0: at x = (-2 m)^(-2/3) the minimum c + c / 2, c = (-2 m)^(1/3) = exp(log(-m - m) / 3)
    const Tensor exists = m.less(zero);
    const Tensor s = Tensor::where(exists, m, one.negative()).negative();
    const Tensor c = ((s + s).log() / 3.0).exp();
    return {Tensor::where(exists, lo.minimum(c + c * 0.5), lo), hi};
}


// The regression slope ----------------------------------------------------------------------------

/// The number of equidistant points of the least-squares fit.
constexpr int64_t kPoints = 20;

/// The row (1, 20) of the index i of the points, or of their weights 2 i - 19.
Tensor aux_points_row(const Tensor &like, bool weights) {
    std::vector<double> row(kPoints);
    for (int64_t i = 0; i < kPoints; ++i) {
        row[std::size_t(i)] = weights ? double(2 * i - (kPoints - 1)) : double(i);
    }
    return Tensor::like(like, row, {1, kPoints});
}

/// The sum over the points, from the right.
Tensor aux_sum_from_right(const Tensor &T, const Tensor &zero) {
    Tensor S = zero;
    for (int64_t i = kPoints - 1; i >= 0; --i) {
        S = T.slice(-1, i, i + 1) + S;
    }
    return S;
}

/// The slope from the weighted sum S over [l, u]: 0 for an empty range.
Tensor aux_fit_slope(const Tensor &S, const Tensor &l, const Tensor &u) {
    const Tensor zero = l.zeros_like(), one = l.ones_like();
    const Tensor empty = u.less_equal(l);
    const Tensor denominator = Tensor::where(empty, one, (u - l) * 70.0);
    return Tensor::where(empty, zero, S.divide(denominator));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of priv_monotone_line are wrong.
void aux_check_inputs(Activation activation) {
    if (!(activation == Activation::softplus || activation == Activation::root ||
          activation == Activation::inv_sqrt_root)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("priv_monotone_line: softplus, root or inv_sqrt_root"));
    }
}

/// Raises if a neuron's lower bound is outside the domain of the activation: root takes x >= 0,
/// inv_sqrt_root x > 0.
void aux_check_domain(Activation activation, const Tensor &l) {
    const Tensor inside = activation == Activation::root ? l.greater_equal(l.zeros_like())
                                                         : l.greater(l.zeros_like());
    if (activation != Activation::softplus && inside.numel() > 0 &&
        inside.reshape({inside.numel()}).min(0).item() < 1) {
        CORA_FAIL(Error::out_of_domain,
                  activation == Activation::root
                      ? "evaluate: root needs x >= 0 at every neuron"
                      : "evaluate: inv_sqrt_root needs x > 0 at every neuron");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The slope and the line --------------------------------------------------------------------------

Tensor priv_regression_slope(const Tensor &l, const Tensor &u,
                             const std::function<Tensor(const Tensor &)> &middle) {
    // check inputs
    InputChecks checks;

    // 1. the spacing of the points
    const Tensor h = (u - l).divide(l.ones_like() * double(kPoints - 1));
    // 2. the points x_i = l + i h
    const Tensor X = l + h.multiply(aux_points_row(l, false));
    // 3. the middles at the points, weighted
    const Tensor T = middle(X).multiply(aux_points_row(l, true));
    // 4. their sum, from the right
    const Tensor S = aux_sum_from_right(T, l.zeros_like());
    // 5. the slope of the fit
    return aux_fit_slope(S, l, u);
}

PrivLine priv_monotone_line(Activation activation, const Tensor &l, const Tensor &u,
                            bool regression) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(activation);
    }

    // 1. fail outside the domain of the activation
    aux_check_domain(activation, l);
    // 2. the function and its derivative
    const Monotone fn = aux_function(activation);
    // 3. the values at the ends
    const Tensor fl = fn.f(l), fu = fn.f(u);
    // 4. fail beyond the float range
    priv_check_finite(fl, fu);
    // 5. the slope: Singh's (the smaller derivative at an end) or the least-squares fit's
    const Tensor m =
        !regression ? (activation == Activation::softplus ? fn.derivative(l) : fn.derivative(u))
                    : priv_regression_slope(l, u, fn.f);
    // 6. f(x) - m x at the ends
    const Tensor gl = fl - m.multiply(l), gu = fu - m.multiply(u);
    // 7. the inner extremum where f' = m inside the range
    const auto [lo, hi] = aux_band(activation, m, gl.minimum(gu), gl.maximum(gu));
    // 8. the line: the middle of the band, its radius
    return {m, (hi + lo) * 0.5, (hi - lo) * 0.5};
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
