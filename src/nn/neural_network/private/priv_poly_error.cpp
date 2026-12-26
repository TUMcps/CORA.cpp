// priv_poly_error - the error of a fitted polynomial of the ReLU, the sigmoid or tanh
//
// On each cell [a, b] the difference g = f - p lies between its values at the ends, widened by
// (b - a)^2 / 8 times g'' over the cell (f'' over the cell minus p'' by interval Horner). The
// ReLU's two linear pieces are bracketed apart, so 0 is a border. The constant then moves by the
// middle of the bracket, and the radius counts that move as it rounded.
//
// The arithmetic rounds to nearest, with the machine's exp, on every backend, while the formula is
// proven for outward rounding: |f - p| <= d holds up to the rounding of the operations.
//
// Syntax:
//           PrivApprox a = priv_poly_error(Activation::tanh, coeffs, l, u);
//           PrivApprox a = priv_poly_error(Activation::tanh, coeffs, l, u, cells);
//
// Inputs:
//           activation - relu, sigmoid or tanh
//           coeffs - the fit, highest power first
//           l - the lower end of the range
//           u - the upper end, at least l
//           cells - optional, the number of cells (per piece of the ReLU); 0, the default, is 64
//               for the ReLU up to order 7, else 1024
//
// Outputs:
//           a - coeffs with the constant moved, and d with |f - p| <= d on [l, u] up to rounding
//
// See also: priv_activation_poly.h
//
// References:
//    [1] T. Ladner, M. Althoff. "Automatic abstraction refinement in neural network verification
//        using sensitivity analysis", HSCC 2023.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Niklas Kochdumper, Sebastian Sigl
// CORA: nn/layers/nonlinear/@nnActivationLayer/computeApproxPoly.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_activation_poly.h"
#include "nn/neural_network/private/priv_layers.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Intervals, one per cell.
struct Range {
    Tensor lo, hi;
};

/// The part of f that a bracket runs over: the two pieces of the ReLU, or a smooth activation.
enum class Piece { zero, identity, sigmoid, tanh };

/// The least and largest of g = f - p over a range.
using Bracket = std::pair<double, double>;

/// The cells of the error. The ReLU's g is a polynomial on each side of 0, so the second-order
/// term of a cell is small: kReluCells stay within 0.3 % of the true error up to kReluOrder.
constexpr int kCells = 1024, kReluCells = 64, kReluOrder = 7;


// Intervals ---------------------------------------------------------------------------------------

Range aux_add(const Range &a, const Range &b) { return {a.lo + b.lo, a.hi + b.hi}; }

/// The smallest and the largest of the four corner products.
Range aux_mul(const Range &a, const Range &b) {
    const Tensor ll = a.lo.multiply(b.lo), lh = a.lo.multiply(b.hi);
    const Tensor hl = a.hi.multiply(b.lo), hh = a.hi.multiply(b.hi);
    return {ll.minimum(lh).minimum(hl.minimum(hh)), ll.maximum(lh).maximum(hl.maximum(hh))};
}


// The activation and the fit ----------------------------------------------------------------------

/// f at the points from below and from above.
Range aux_value(Piece piece, const Tensor &x) {
    switch (piece) {
    case Piece::zero:
        return {x.zeros_like(), x.zeros_like()};
    case Piece::identity:
        return {x, x};
    case Piece::sigmoid:
        return {priv_sigmoid_lower(x), priv_sigmoid_upper(x)};
    case Piece::tanh:
        break;
    }
    // tanh a = 2 sigmoid(2 a) - 1
    const Tensor lo = priv_sigmoid_lower(x + x), hi = priv_sigmoid_upper(x + x);
    const Tensor one = x.ones_like();
    return {(lo + lo) - one, (hi + hi) - one};
}

/// f'' over the cells: s is the range of f on them (f rises), a polynomial of s for the S-shapes.
Range aux_second(Piece piece, const Range &s) {
    const Tensor one = s.lo.ones_like(), two = one + one;
    switch (piece) {
    case Piece::zero:
    case Piece::identity:
        return {s.lo.zeros_like(), s.lo.zeros_like()};
    case Piece::sigmoid:
        // s (1 - s) (1 - 2 s)
        return aux_mul(aux_mul(s, {one - s.hi, one - s.lo}),
                       {one - (s.hi + s.hi), one - (s.lo + s.lo)});
    case Piece::tanh:
        break;
    }
    // -2 t (1 - t) (1 + t)
    return aux_mul({two.negative(), two.negative()},
                   aux_mul(aux_mul(s, {one - s.hi, one - s.lo}), {one + s.lo, one + s.hi}));
}

/// p(x) as the sum c_0 + (c_1 x + (c_2 x^2 + ...)) with the powers x x^(k-1).
Tensor aux_value_of_fit(const std::vector<double> &coeffs, const Tensor &x) {
    const std::size_t n = coeffs.size();
    std::vector<Tensor> power{x.ones_like()};
    for (std::size_t k = 1; k < n; ++k) {
        power.push_back(x.multiply(power.back()));
    }
    Tensor sum = x.zeros_like();
    // from the highest power down to the constant
    for (std::size_t k = n; k-- > 0;) {
        sum = power[k] * coeffs[n - 1 - k] + sum;
    }
    return sum;
}

/// p'' over the cells, by Horner on intervals with the value and the slope.
Range aux_second_of_fit(const std::vector<double> &coeffs, const Range &x) {
    const Range zero{x.lo.zeros_like(), x.lo.zeros_like()};
    Range v = zero, v1 = zero, v2 = zero;
    for (const double c : coeffs) {
        const Tensor point = x.lo.ones_like() * c;
        v2 = aux_add(aux_add(v1, v1), aux_mul(v2, x));
        v1 = aux_add(v, aux_mul(v1, x));
        v = aux_add({point, point}, aux_mul(v, x));
    }
    return v2;
}


// The cells ---------------------------------------------------------------------------------------

/// Raises if an entry is NaN: minimum and maximum could drop it.
void aux_refuse_nan(std::initializer_list<Tensor> values) {
    for (const Tensor &v : values) {
        if (v.isnan().max(0).item() > 0) {
            CORA_FAIL(Error::out_of_float_range, "the error of the fit left the float range");
        }
    }
}

/// The borders of the cells: l, then steps of the width held at u, then u.
std::vector<double> aux_borders(double l, double u, int cells) {
    const double h = (u - l) / double(cells);
    std::vector<double> borders;
    double x = l;
    for (int i = 0; i < cells; ++i) {
        borders.push_back(x);
        x = std::min(x + h, u);
    }
    borders.push_back(u);
    return borders;
}

/// The least and largest of the piece minus p over [l, u].
CORA_FROM_NUMBERS Bracket aux_bracket(Piece piece, const std::vector<double> &coeffs, double l,
                                      double u, int cells) {
    // the borders, f and p there
    const auto n = int64_t(cells);
    const Tensor x = Tensor::from_data(aux_borders(l, u, cells), {n + 1});
    const Range f = aux_value(piece, x);
    const Tensor p = aux_value_of_fit(coeffs, x);
    const Tensor below = f.lo - p, above = f.hi - p;

    // the ends of every cell, and the curvature of f - p on it
    const Range cell{x.slice(0, 0, n), x.slice(0, 1, n + 1)};
    const Range s = aux_second(piece, {f.lo.slice(0, 0, n), f.hi.slice(0, 1, n + 1)});
    const Range q = aux_second_of_fit(coeffs, cell);
    const Range g{s.lo - q.hi, s.hi - q.lo};
    const Tensor la = below.slice(0, 0, n), lb = below.slice(0, 1, n + 1);
    const Tensor ha = above.slice(0, 0, n), hb = above.slice(0, 1, n + 1);
    aux_refuse_nan({g.lo, g.hi, la, lb, ha, hb});

    // the error of linear interpolation: (b - a)^2 / 8 times the curvature
    const Tensor width = cell.hi - cell.lo, share = width.multiply(width) * 0.125;
    const Tensor lo = la.minimum(lb) - share.multiply(g.hi.maximum(0.0));
    const Tensor hi = ha.maximum(hb) + share.multiply(g.lo.negative().maximum(0.0));
    return {lo.min(0).item(), hi.max(0).item()};
}

/// The bracket of the activation minus p: the ReLU's on the pieces that the range reaches.
Bracket aux_activation_bracket(Activation activation, const std::vector<double> &coeffs, double l,
                               double u, int cells) {
    if (activation != Activation::relu) {
        const Piece piece = activation == Activation::sigmoid ? Piece::sigmoid : Piece::tanh;
        return aux_bracket(piece, coeffs, l, u, cells);
    }
    if (u <= 0) {
        return aux_bracket(Piece::zero, coeffs, l, u, cells);
    }
    if (0 <= l) {
        return aux_bracket(Piece::identity, coeffs, l, u, cells);
    }
    // both pieces, split at 0
    const Bracket low = aux_bracket(Piece::zero, coeffs, l, 0.0, cells);
    const Bracket high = aux_bracket(Piece::identity, coeffs, 0.0, u, cells);
    return {std::min(low.first, high.first), std::max(low.second, high.second)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int priv_poly_cells(Activation activation, int order) {
    // 1. few for the ReLU of a low order
    return activation == Activation::relu && order <= kReluOrder ? kReluCells : kCells;
}

PrivApprox priv_poly_error(Activation activation, std::vector<double> coeffs, double l, double u,
                           int cells) {
    // 1. the cells of the activation and the order, unless given
    if (cells == 0) {
        cells = priv_poly_cells(activation, int(coeffs.size()) - 1);
    }
    // 2. the least and the largest of the activation minus the fit
    const auto [lo, hi] = aux_activation_bracket(activation, coeffs, l, u, cells);
    // 3. the constant moves to the middle
    const double c0 = coeffs.back(), moved = c0 + (lo + hi) * 0.5;
    coeffs.back() = moved;
    // 4. the radius from the move as it rounded
    const double d = std::max(hi - (moved - c0), (moved - c0) - lo);
    // 5. refused: an error that bounds nothing
    if (!std::isfinite(d) || !std::isfinite(moved)) {
        CORA_FAIL(Error::out_of_float_range, "the error of the fit left the float range");
    }
    // 6. the fit and its radius
    return {coeffs, d};
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
