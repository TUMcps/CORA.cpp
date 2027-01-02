// priv_layers - the rows of a set that goes through the layers, and the layer of order k
//
// The state of an evaluation: the rows of the set (centre, dependent generators with the mask of
// those whose exponents are all even, independent generators) that the layers map. A layer whose
// neurons have an order above 1 (or that reduces the generators) is evaluated neuron by neuron on
// the host, which needs the exponents and the identifiers of the factors; the rows then track
// them (track), and an independent generator remembers the column of the input it came from.
//
// Syntax:
//           priv_layer_poly(rows, activation, orders, errors_in_gi, options, &errors);
//
// Inputs:
//           rows - after the affine map of the layer
//           orders - one per neuron
//
// Outputs:
//           rows - after the activation
//           errors - the radius of each neuron's error
//
// See also: evaluate.cpp, priv_evaluate_points.cpp, priv_slopes.cpp, priv_evaluate_factors.cpp,
//           priv_poly_power.h, priv_activation_poly.h

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       13-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nonlinear/@nnActivationLayer/evaluatePolyZonotope.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <cstdint>
#include <exception>
#include <functional>
#include <utility>
#include <vector>

namespace cora::nn {

/// The line of an activation over a range: y in slope x + offset +- radius.
struct PrivLine {
    Tensor slope, offset, radius;
};

/// The value of an activation at z and its derivative there (neuron by neuron).
struct PrivDerivative {
    Tensor value, derivative;
};

/// Per layer the 2-norm, per neuron, of the derivative of the outputs with respect to the input of
/// the layer's activation at the point x (in) (sensitivity.cpp).
std::vector<std::vector<double>> priv_neuron_sensitivity(const std::vector<Layer> &layers,
                                                         const std::vector<Activation> &activations,
                                                         const Tensor &x);

/// The image of the interval [l, u] under the activation (an interval function of each neuron).
std::pair<Tensor, Tensor> priv_activation_box(Activation a, const Tensor &l, const Tensor &u);

/// The activation at z and its derivative (CORA's getDf(1)); a group sort or a product has none.
PrivDerivative priv_activation_derivative(Activation activation, const Tensor &z);

/// The sigmoid at x from below, 1 - 1 / (1 + exp x).
Tensor priv_sigmoid_lower(const Tensor &x);

/// The sigmoid at x from above, 1 / (1 + exp(-x)).
Tensor priv_sigmoid_upper(const Tensor &x);

/// The sigmoid's line at the slope m over [l, u], offset and radius by the extremum of f(x) - m x.
PrivLine priv_sigmoid_line(const Tensor &m, const Tensor &l, const Tensor &u);

/// The rows of a set that goes through the layers: the center, the dependent generators, the mask
/// of those with only even exponents (1, h), the independent generators. Tracked rows also hold
/// the exponents, the factors' identifiers, and the input column of each independent generator.
struct PrivRows {
    Tensor c, G, GI, even;
    int64_t new_factors = 0;
    bool track = false;
    sets::Exponents E;
    std::vector<int64_t> ids, gi_src;
    int64_t last_id = 0;
};

/// The bounds of every row, summed as CORALean's PolyZonotope.interval.
std::pair<Tensor, Tensor> priv_bounds(const PrivRows &r);

/// The columns of a polynomial zonotope, which the layers map row by row (one row per neuron):
/// the center (n, 1), the generators (n, h) and (n, q).
struct PrivColumns {
    explicit PrivColumns(const sets::PolyZonotope &X);
    Tensor c, G, GI;
};

/// The polynomial zonotope of the columns c (n, 1), G (n, h) and GI (n, q).
sets::PolyZonotope priv_of_columns(const Tensor &c, const Tensor &G, const Tensor &GI,
                                   sets::Exponents E, std::vector<int64_t> ids);

/// The rows of a column set with the dependent generators G (exponents E) and the independent GI.
PrivRows priv_rows(const Tensor &c, const Tensor &G, const Tensor &GI, const sets::Exponents &E);


// The layers that add or track factors ------------------------------------------------------------

/// Appends the error generators D (one column each) as new dependent factors.
void priv_new_factors(PrivRows &r, const Tensor &D);

/// Adds count factors with identifiers beyond all of ids, each with its column of the exponents E.
void priv_append_factors(sets::Exponents &E, std::vector<int64_t> &ids, int64_t count);

/// The rows of a polynomial zonotope that track their exponents and factors, for the layers of
/// order k.
PrivRows priv_tracked_rows(const sets::PolyZonotope &X);

/// The set with its independent generators made dependent, each with a factor of its own.
sets::PolyZonotope priv_restructured(const sets::PolyZonotope &X);

/// The set of the pairs: the input rows of X beside the tracked output rows r, which depend on the
/// same factors.
sets::PolyZonotope priv_joint(const sets::PolyZonotope &X, const PrivRows &r);

/// The outputs of the layers at the points x (N, in), one per row, in plain floating point.
Tensor priv_evaluate_points(const std::vector<Layer> &layers,
                            const std::vector<Activation> &activations, bool chain,
                            const Tensor &x);

/// The values of the activation at the points, the neurons along axis (a product pairs neuron i
/// with neuron i + n / 2 of that axis).
Tensor priv_apply(Activation activation, const Tensor &x, int axis = -1);

/// A product layer's pre-activation [a; b] along the last axis: its halves a and b.
std::pair<Tensor, Tensor> priv_halves(const Tensor &x, int axis = -1);

/// The linear part of a line on rows x (..., n): m x for a neuron by neuron activation; for a
/// product [m_a a + m_b b; 0] with m = [m_a; m_b] (the transpose priv_slope_times_t: [m_a g_a;
/// m_b g_a] of g = [g_a; g_b]).
Tensor priv_slope_times(Activation activation, const Tensor &m, const Tensor &x);
Tensor priv_slope_times_t(Activation activation, const Tensor &m, const Tensor &g);

/// The derivative at the points (..., n) as a slope of priv_slope_times_t: f'(x), and for a
/// product [b; a] (a ReLU's is 0 at 0, as autograd's; sign's 0).
Tensor priv_derivative(Activation activation, const Tensor &x);

/// The elementary parts of priv_apply, priv_derivative and of a product's priv_slope_times_t, which
/// those call (priv_elementary_activations.cpp).
Tensor priv_elementary_value(Activation activation, const Tensor &x);
Tensor priv_elementary_derivative(Activation activation, const Tensor &x);
Tensor priv_product_slope_times_t(const Tensor &m, const Tensor &g);

/// The line of a product layer on its input zonotope c (B, n), G (B, q, n), dr (B, n) (or none):
/// slopes [c_b; c_a], the rest (G_a beta)(G_b beta) by two scaled squares (docs/nn_verification.md,
/// "Products"), widened by the rounding (`outward`: by its bound); the second half's line is 0.
PrivLine priv_product_line(const Tensor &c, const Tensor &G, const Tensor &dr,
                           bool outward = false);

/// The line of the activation over the ranges by the method of the options (singh or regression).
PrivLine priv_line(Activation activation, const Tensor &l, const Tensor &u,
                   const NnOptions &options);


// The lines of the activations --------------------------------------------------------------------

/// The line of x^2 over [l, u]: the secant slope l + u, half way between the chord and the parallel
/// tangent, the radius (u - l)^2 / 8 widened by 8 ulps of max(l^2, u^2), an
/// allowance for the rounding whose size is not proven.
PrivLine priv_square_line(const Tensor &l, const Tensor &u);

/// The line of sign over [l, u]: slope 0, the middle and half the gap of sign(l) and sign(u).
PrivLine priv_sign_line(const Tensor &l, const Tensor &u);

/// The line of floor over [l, u]: slope 0, offset and radius the middle and half of [floor l,
/// floor u] (exact in floats; a range inside one integer step is the constant).
PrivLine priv_floor_line(const Tensor &l, const Tensor &u);

/// The line of exp over [l, u]: the chord's slope m, the middle and half the range of the convex
/// exp(x) - m x (largest at an end, at least its minimum m - m log m), widened by the rounding.
PrivLine priv_exp_line(const Tensor &l, const Tensor &u);

/// The line of 1 / max(x, 1) over [l, u]: the chord's slope m on [max(l, 1), max(u, 1)]; f - m x
/// rises to 1, then is convex: largest at l, u or 1, at least min(f(l) - m l, 2 sqrt(-m)).
PrivLine priv_reciprocal_line(const Tensor &l, const Tensor &u);

/// The line of x^3 over [l, u]: the chord's slope m = l^2 + l u + u^2, the middle and half the
/// range of x^3 - m x (at the ends and at +-sqrt(m / 3) in [l, u]), widened by the rounding.
PrivLine priv_cube_line(const Tensor &l, const Tensor &u);

/// The line of 1 / x over [l, u] with l > 0: the chord's slope -1 / (l u); 1 / x - m x is convex,
/// largest at l or u, at least 2 sqrt(-m). A bound l <= 0 fails with Error::out_of_float_range.
PrivLine priv_inverse_line(const Tensor &l, const Tensor &u);

/// The range [lo, hi] of sin (cos) over [l, u]: the ends' values widened by the rounding, 1 (-1)
/// where a maximum (minimum) of the function may lie inside (tested with widened quotients).
std::pair<Tensor, Tensor> priv_trig_box(const Tensor &l, const Tensor &u, bool cosine);

/// The line of sin (cos) over [l, u]: the tangent at the middle with radius (half width)^2 / 2
/// (|f''| <= 1), or slope 0 over priv_trig_box where that is narrower; widened by the rounding.
PrivLine priv_trig_line(const Tensor &l, const Tensor &u, bool cosine);

/// The line of softplus, root (x >= 0) or inv_sqrt_root (x > 0) over [l, u] at the regression slope
/// (CORA's default) or Singh's: the band of f(x) - m x over the ends and its closed-form inner
/// extremum (CORALean's softplus/root/invSqrtRootLineRelaxation, bit for bit at nearest).
PrivLine priv_monotone_line(Activation activation, const Tensor &l, const Tensor &u,
                            bool regression);

/// The least-squares slope through 20 points of [l, u] whose middles are middle(x) (CORALean's
/// regressionSlope): zero where u <= l.
Tensor priv_regression_slope(const Tensor &l, const Tensor &u,
                             const std::function<Tensor(const Tensor &)> &middle);


// The group sort ----------------------------------------------------------------------------------

/// The rows x (..., n) with each group of g consecutive neurons sorted ascending (the last group
/// may be shorter: CORA pads with inf and cuts the padding).
Tensor priv_group_sort(const Tensor &x, int64_t group);

/// The gradient (..., n) at the input of a group sort of the pre-activations x (..., n) from the
/// gradient grad at its output: the entry of each sorted position goes back to where it came from.
Tensor priv_group_sort_t(const Tensor &x, const Tensor &grad, int64_t group);


// The bounds beyond the float range ---------------------------------------------------------------

/// Fails with Error::out_of_float_range unless every entry of l and u is finite: a bound beyond the
/// float range (an exp that overflows) has no line.
void priv_check_finite(const Tensor &l, const Tensor &u);

/// Whether the error is priv_check_finite's (Error::out_of_float_range).
bool priv_is_out_of_range(const std::exception &error);

/// The mask (1, h) of the generators whose exponents are all even.
Tensor priv_even_mask(const Tensor &like, const sets::Exponents &E);

/// The layer of order k on tracked rows: reduction, the polynomial of every neuron, the errors.
void priv_layer_poly(PrivRows &r, Activation activation, const std::vector<int> &orders,
                     bool errors_in_gi, const NnOptions &options, std::vector<double> *errors);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
