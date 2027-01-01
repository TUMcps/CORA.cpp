// evaluate - an enclosure of the outputs of a network over a set
//
// A set goes through the layers, each a linear map followed by its activation: the linear maps act
// exactly on the center and the generators, and an activation over the range [l, u] of a neuron is
// enclosed by one line and an error, y in slope x + offset +- radius (poly_method "singh" or
// "regression", order 1). Singh is the tightest parallelogram [4, Thm. 3.1 and 3.2]; regression is
// the least-squares line through 20 equidistant points of [l, u], shifted by the middle of its
// difference to the activation, whose bounds are those of the ends and of the points where
// f'(x) = slope (RegressionError::extremum, the default) or of the derivative's bracket
// (RegressionError::bracket). The radius is a new independent generator per neuron. Points, errors
// as new factors and layers of order above 1 are in files of private/: no proof covers them.
//
// A polynomial zonotope of tensors keeps its shape through activations alone, and gets that of a
// last convolution; new factors of the errors have new identifiers, which no other set has (#436).
//
// Syntax:
//           y = nn.evaluate(x);
//           Y = nn.evaluate(X);
//           Y = nn.evaluate(X, options);
//           y = nn.evaluate(X_poly_zonotope, options);
//           XY = nn.evaluate_with_input(X);
//
// Inputs:
//           nn - the network, a chain or a graph of layers
//           x - points, one per row (N, in)
//           X - a zonotope or polynomial zonotope of dimension in (a zonotope may be a batch)
//           options - the approximation of the activations: poly_method, regression_error, the
//             order per neuron, whether the errors are independent generators, the generator limits
//             (optional, defaults: singh, extremum, order 1, independent, no limit)
//           X_poly_zonotope - a polynomial zonotope of dimension in
//
// Outputs:
//           y - the outputs, one per row (N, out); for a polynomial zonotope the set of the
//             outputs, with the factors and exponents of the input
//           Y - a zonotope that contains the outputs of all points of X
//           XY - the set of the pairs (x, N(x)), dimension in + out
//
// See also: cora/nn/neural_network/neural_network.h, Zonotope::interval
//
// References:
//    [1] N. Kochdumper, C. Schilling, M. Althoff, S. Bak. "Open- and closed-loop neural network
//        verification using polynomial zonotopes", NFM 2023 (arXiv:2207.02715).
//    [2] T. Ladner, M. Althoff. "Automatic abstraction refinement in neural network verification
//        using sensitivity analysis", HSCC 2023.
//    [3] H.-D. Tran et al. "Star-based reachability analysis of deep neural networks", FM 2019,
//        LNCS 11800, pp. 670-686.
//    [4] G. Singh, T. Gehr, M. Mirman, M. Puschel, M. Vechev. "Fast and effective robustness
//        certification", NeurIPS 2018.
//    [5] L. Koller, T. Ladner, M. Althoff. "Set-based training for neural network verification",
//        TMLR 2025 (arXiv:2401.14961).
//    [6] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Tobias Ladner, Sebastian Sigl, Lukas Koller
// CORA: nn/@neuralNetwork/evaluate.m
// CORA: nn/@neuralNetwork/evaluate_.m
// CORA: nn/layers/nonlinear/nnReLULayer.m
// CORA: nn/layers/nonlinear/nnSigmoidLayer.m
// CORA: nn/layers/nonlinear/nnTanhLayer.m
// CORA: nn/layers/nonlinear/nnSShapeLayer.m
// CORA: nn/layers/nonlinear/nnSquareLayer.m
// CORA.cpp only: the sign activation (no CORA layer)
// CORA.cpp only: exp and the reciprocal 1 / max(x, 1), a softmax's parts (no CORA layer)
// CORA: nn/layers/nonlinear/@nnActivationLayer/evaluatePolyZonotope.m
// CORA: nn/layers/nonlinear/@nnActivationLayer/computeApproxPoly.m
// CORALean: NN/Layers/Operations/SigmoidRegressionExactRelaxation.lean
// CORALean: NN/Layers/Operations/SigmoidSingh.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "nn/neural_network/private/priv_check_elements.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_outward.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The line of an activation -----------------------------------------------------------------------

using Line = PrivLine;

/// The sigmoid's value from below, 1 - 1 / (1 + exp x), and from above, 1 / (1 + exp(-x)): the
/// enclosure of the oracle's sigmoidEnclosure (at nearest both are the machine's results).
Tensor aux_sigmoid_lo(const Tensor &x) {
    const Tensor one = x.ones_like();
    return one - one.divide((one + x.exp()).maximum(1.0));
}

Tensor aux_sigmoid_hi(const Tensor &x) {
    const Tensor one = x.ones_like();
    return one.divide((one + x.negative().exp()).maximum(1.0));
}

/// The sigmoid's line by Singh's transformer (the oracle's sigmoidSinghRelaxation): the slope is
/// the smaller lower bound sig(x) sig(-x) of the derivative at the ends.
Line aux_line_sigmoid_singh(const Tensor &l, const Tensor &u) {
    const Tensor zero = l.zeros_like();
    auto derivative = [&](const Tensor &x) {
        return aux_sigmoid_lo(x).maximum(zero).multiply(aux_sigmoid_lo(x.negative()).maximum(zero));
    };
    const Tensor slope = derivative(l).minimum(derivative(u));
    const Tensor lo = aux_sigmoid_lo(l) - slope.multiply(l);
    const Tensor hi = aux_sigmoid_hi(u) - slope.multiply(u);
    const Tensor offset = (lo + hi) * 0.5;
    return {slope, offset, (hi - offset).maximum(offset - lo)};
}

/// The line over [l, u] by Singh's transformer (bit for bit with the oracle at nearest).
Line aux_line_singh(Activation activation, const Tensor &l, const Tensor &u) {
    const Tensor zero = l.zeros_like(), one = l.ones_like();
    switch (activation) {
    case Activation::identity:
        return {one, zero, zero};
    case Activation::relu: {
        // exact if l >= 0 or u <= 0, else slope u / (u - l); half the gap to relu is the line
        const Tensor negative = u.less_equal(zero), positive = zero.less_equal(l);
        // denominator 1 where stable (no 0 / 0), else at least the least normal (finite u / den^2)
        const Tensor cross = u.greater(zero).multiply(l.less(zero));
        const Tensor den = Tensor::where(cross, (u - l).maximum(least_normal(l.dtype())), one);
        const Tensor secant = u.divide(den).minimum(1.0).maximum(0.0);
        const Tensor slope = Tensor::where(negative, zero, Tensor::where(positive, one, secant));
        const Tensor gap = (u - slope.multiply(u)).maximum(slope.multiply(l).negative()) * 0.5;
        return {slope, gap, gap};
    }
    case Activation::sigmoid:
        return aux_line_sigmoid_singh(l, u);
    case Activation::tanh: {
        // the sigmoid's line at the doubled range, scaled by 4 and shifted by -1
        const Line s = aux_line_sigmoid_singh(l + l, u + u);
        const Tensor four = (s.slope + s.slope) + (s.slope + s.slope);
        return {four, (s.offset + s.offset) + (-1.0), s.radius + s.radius};
    }
    case Activation::square:
        return priv_square_line(l, u);
    case Activation::sign:
        return priv_sign_line(l, u);
    case Activation::floor:
        return priv_floor_line(l, u);
    // x^3 and 1 / x (nn4sys)
    case Activation::cube:
        return priv_cube_line(l, u);
    case Activation::inverse:
        return priv_inverse_line(l, u);
    // sin and cos (ml4acopf)
    case Activation::sin:
    case Activation::cos:
        return priv_trig_line(l, u, activation == Activation::cos);
    case Activation::exp:
        return priv_exp_line(l, u);
    case Activation::reciprocal:
        return priv_reciprocal_line(l, u);
    case Activation::softplus:
    case Activation::root:
    case Activation::inv_sqrt_root:
        return priv_monotone_line(activation, l, u, false);
    case Activation::product:
    case Activation::group_sort:
        break;
    }
    CORA_FAIL(Error::not_supported, "a product or group_sort layer has no line of its "
                                    "bounds; a product only NeuralNetwork::verify takes it, a "
                                    "group sort only points");
}


// The regression line -----------------------------------------------------------------------------

/// The least-squares slope through 20 points of [l, u] of the sigmoid's enclosure (bit for bit with
/// the oracle's regressionSlope at nearest): priv_regression_slope with the middles of sigmoid.
Tensor aux_regression_slope(const Tensor &l, const Tensor &u) {
    return priv_regression_slope(
        l, u, [](const Tensor &X) { return (aux_sigmoid_lo(X) + aux_sigmoid_hi(X)) * 0.5; });
}

/// The sigmoid's line at the clamped regression slope with the bracket's error (bit for bit with
/// the oracle's sigmoidRegressionRelaxation at nearest); the slope-zero line where it is tighter.
Line aux_line_sigmoid_bracket(const Tensor &l, const Tensor &u) {
    const Tensor zero = l.zeros_like();
    const Tensor width = u - l;
    const Tensor m = aux_regression_slope(l, u);
    // the derivative bracket and the clamped slope
    const Tensor f_lo_l = aux_sigmoid_lo(l), f_hi_l = aux_sigmoid_hi(l);
    const Tensor d_lo = f_lo_l.maximum(zero).multiply(aux_sigmoid_lo(u.negative()).maximum(zero));
    const Tensor d_hi = aux_sigmoid_hi(u).multiply(aux_sigmoid_hi(l.negative()));
    const Tensor lambda = d_lo.maximum(d_hi.minimum(m));
    // the error of the bracket
    const Tensor lo = (f_lo_l - lambda.multiply(l)) + (d_lo - lambda).multiply(width);
    const Tensor hi = (f_hi_l - lambda.multiply(l)) + (d_hi - lambda).multiply(width);
    const Tensor offset = (lo + hi) * 0.5;
    const Tensor error = (hi - offset).maximum(offset - lo);
    // the slope-zero line
    const Tensor f_hi_u = aux_sigmoid_hi(u);
    const Tensor offset0 = (f_lo_l + f_hi_u) * 0.5;
    const Tensor error0 = (f_hi_u - offset0).maximum(offset0 - f_lo_l);
    const Tensor use = error.less_equal(error0);
    return {Tensor::where(use, lambda, zero), Tensor::where(use, offset, offset0),
            Tensor::where(use, error, error0)};
}

/// The sigmoid's line at the slope m with the error of the extremum of sigma(t) - m t (bit for bit
/// with the oracle's sigmoidExtremumRelaxation at nearest): the bounds over the ends and the
/// intervals of the stationary points +-2 artanh sqrt(1 - 4 m) in [l, u].
Line aux_line_sigmoid_extremum(const Tensor &m, const Tensor &l, const Tensor &u) {
    const Tensor zero = l.zeros_like(), one = l.ones_like();
    // upper and lower bound of sigma(t) - m t on [a, b]: sigma at one end, m t at the other
    const auto range = [&](const Tensor &a, const Tensor &b) {
        const Tensor ma = m.multiply(a), mb = m.multiply(b);
        return std::pair{aux_sigmoid_hi(b) - ma.minimum(mb), aux_sigmoid_lo(a) - ma.maximum(mb)};
    };
    const Tensor ml = m.multiply(l), mu = m.multiply(u);
    Tensor hi = (aux_sigmoid_hi(l) - ml).maximum(aux_sigmoid_hi(u) - mu);
    Tensor lo = (aux_sigmoid_lo(l) - ml).minimum(aux_sigmoid_lo(u) - mu);
    // the stationary points exist for 0 < m <= 1/4 only; 4 m is the repeated sum m + (m + (m + m))
    const Tensor four_m = m + (m + (m + m));
    const Tensor exists =
        Tensor::where(m.less_equal(zero), zero, Tensor::where(one.less(four_m), zero, one));
    // artanh of the root from below (capped below one) and above, rounded the machine's way
    const double cap = 1.0 - machine_eps(m.dtype()); // the oracle's in float64; it has no float32
    // sqrtDown is the radicand over sqrtUp (the machine's root), zero where that is not positive
    const Tensor radicand = one - four_m;
    const Tensor root = radicand.sqrt();
    const Tensor root_down =
        Tensor::where(zero.less(root), radicand.maximum(0.0).divide(root), zero);
    const Tensor s_lo = root_down.maximum(0.0).minimum(cap);
    const Tensor artanh_lo = ((one + s_lo).divide(one - s_lo)).maximum(1.0).log() * 0.5;
    const Tensor t_lo = Tensor::where(zero.less(one + s_lo), artanh_lo + artanh_lo, zero);
    const Tensor artanh_hi = ((one + root).divide(one - root)).log() * 0.5;
    const Tensor t_hi = artanh_hi + artanh_hi;
    const Tensor hi_exists = zero.less(one - root);
    // the part of [a, b] that holds t0 (the two ends in either order), folded into hi and lo
    const Tensor lowest = t_lo.minimum(t_hi), highest = t_lo.maximum(t_hi);
    const auto fold = [&](const Tensor &a, const Tensor &b, bool negate) {
        const Tensor from = Tensor::where(hi_exists, a.maximum(lowest), a.maximum(t_lo));
        const Tensor to = Tensor::where(hi_exists, b.minimum(highest), b);
        const Tensor take = Tensor::where(exists.greater(zero), from.less_equal(to), zero);
        const Tensor box_lo = negate ? to.negative() : from, box_hi = negate ? from.negative() : to;
        const auto [top, bottom] = range(box_lo, box_hi);
        hi = Tensor::where(take, hi.maximum(top), hi);
        lo = Tensor::where(take, lo.minimum(bottom), lo);
    };
    fold(l, u, false);
    fold(u.negative(), l.negative(), true);
    const Tensor offset = (lo + hi) * 0.5;
    return {m, offset, (hi - offset).maximum(offset - lo)};
}

/// The line over [l, u] by the regression slope with the error of the oracle, the extremum's
/// (Layer.sigmoidRegressionExact, Layer.tanhRegressionExact) or the bracket's
/// (Layer.sigmoidRegression, Layer.tanhRegression); the ReLU's line is Singh's.
Line aux_line_regression(Activation activation, const Tensor &l, const Tensor &u,
                         RegressionError error) {
    const auto sigmoid = [&](const Tensor &a, const Tensor &b) {
        return error == RegressionError::extremum
                   ? aux_line_sigmoid_extremum(aux_regression_slope(a, b), a, b)
                   : aux_line_sigmoid_bracket(a, b);
    };
    // sigmoid and tanh by their errors, the monotone layers by theirs, the others by Singh's
    switch (activation) {
    case Activation::sigmoid:
        return sigmoid(l, u);
    case Activation::tanh: {
        const Line s = sigmoid(l + l, u + u);
        const Tensor four = (s.slope + s.slope) + (s.slope + s.slope);
        return {four, (s.offset + s.offset) + (-1.0), s.radius + s.radius};
    }
    case Activation::softplus:
    case Activation::root:
    case Activation::inv_sqrt_root:
        return priv_monotone_line(activation, l, u, true);
    default:
        return aux_line_singh(activation, l, u);
    }
}

/// The line of the activation over [l, u] by the method.
Line aux_line(Activation activation, const Tensor &l, const Tensor &u, const NnOptions &options) {
    // exp, the reciprocals and x^3 have one line in every method
    if (activation == Activation::exp || activation == Activation::reciprocal ||
        activation == Activation::cube || activation == Activation::inverse ||
        activation == Activation::sin || activation == Activation::cos ||
        options.poly_method == PolyMethod::singh) {
        return aux_line_singh(activation, l, u);
    }
    if (options.poly_method == PolyMethod::regression) {
        return aux_line_regression(activation, l, u, options.regression_error);
    }
    CORA_FAIL(Error::not_supported, "this poly_method is for polynomial zonotopes");
}


// The rows of a set -------------------------------------------------------------------------------

using Rows = PrivRows;


// The layers on a set -----------------------------------------------------------------------------

/// The bounds of every row (bound_approx), summed as the oracle's PolyZonotope.interval: the
/// center, then the reach of G, then that of GI, each rounded on its own (a column of only even
/// exponents contributes half its reach, shifted by half the column).
std::pair<Tensor, Tensor> aux_bounds(const Rows &r) {
    // an all-even column narrows the range here, which CORALean's layer does not: not compared
    const Tensor odd = r.even.ones_like() - r.even;
    const Tensor shift = r.G.multiply(r.even).sum(-1, true) * 0.5;
    const Tensor reach_G =
        r.G.abs().multiply(r.even).sum(-1, true) * 0.5 + r.G.abs().multiply(odd).sum(-1, true);
    const Tensor reach_GI = r.GI.abs_sum();
    const Tensor mid = r.c + shift;
    return {(mid - reach_G) - reach_GI, (mid + reach_G) + reach_GI};
}

/// The columns of diag(radius) with a positive radius (all of them with keep_zero).
Tensor aux_error_columns(const Tensor &radius, bool keep_zero) {
    const Tensor D = radius.diag();
    if (keep_zero) {
        return D;
    }
    std::vector<int64_t> positive;
    const std::vector<double> values = radius.data();
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (values[i] > 0) {
            positive.push_back(static_cast<int64_t>(i));
        }
    }
    return D.take(positive, -1);
}

// The layers of order k, tracked rows -------------------------------------------------------------

/// The orders of the neurons of layer k: none given is 1, one value is that of
/// every neuron, one per neuron is taken as it is, any other count takes the largest.
std::vector<int> aux_orders(const NnOptions &options, std::size_t k, int64_t neurons) {
    const std::vector<int> given =
        k < options.orders.size() ? options.orders[k] : std::vector<int>{};
    if (given.empty()) {
        return std::vector<int>(std::size_t(neurons), 1);
    }
    if (int64_t(given.size()) == neurons) {
        return given;
    }
    return std::vector<int>(std::size_t(neurons), *std::max_element(given.begin(), given.end()));
}

/// Whether the layer is evaluated neuron by neuron: an order above 1, a limit on the generators,
/// or a poly_method that is not a line.
bool aux_is_poly_layer(Activation activation, const std::vector<int> &orders,
                       const NnOptions &options) {
    if (activation == Activation::identity) {
        return false;
    }
    const bool line_method =
        options.poly_method == PolyMethod::singh || options.poly_method == PolyMethod::regression;
    return !line_method || options.num_generators > 0 ||
           *std::max_element(orders.begin(), orders.end()) > 1;
}

/// The linear map of a layer on the columns of M (in, h): its matrix, or a convolution and a gather
/// on the columns as a batch of inputs, never as a matrix.
Tensor aux_map(const Layer &layer, const Tensor &M) {
    if (!layer.plan) {
        return layer.W.matmul(M);
    }
    return M.shape()[1] == 0 ? M.zeros_like({layer.outputs(), 0})
                             : layer.rows(M.matrix_transpose()).matrix_transpose();
}

/// The layers of the network on the rows: an exact map, then the line and the error of the
/// activation. keep_zero keeps the (zero) generator of a neuron without error. errors, if given,
/// receives per layer the radius of each neuron's error (empty for the identity).
Rows aux_layers(const std::vector<Layer> &layers, const std::vector<Activation> &activations,
                Rows r, bool errors_in_gi, bool keep_zero, const NnOptions &options,
                std::vector<std::vector<double>> *errors = nullptr) {
    for (std::size_t k = 0; k < layers.size(); ++k) {
        // a set goes through a chain only (a graph: points or verify)
        if (layers[k].source != int64_t(k) - 1 || !layers[k].residuals.empty()) {
            CORA_FAIL(Error::not_supported,
                      "layer " + std::to_string(k) +
                          " reads another layer than the one before; sets take a chain");
        }
        r.c = aux_map(layers[k], r.c) + layers[k].b.expand_dims(-1);
        r.G = aux_map(layers[k], r.G);
        r.GI = aux_map(layers[k], r.GI);
        // a layer of order k goes neuron by neuron on tracked rows
        const std::vector<int> orders = aux_orders(options, k, layers[k].outputs());
        if (r.track && aux_is_poly_layer(activations[k], orders, options)) {
            std::vector<double> d;
            priv_layer_poly(r, activations[k], orders, errors_in_gi, options, &d);
            if (errors) {
                errors->push_back(d);
            }
            continue;
        }
        // the range of every neuron, the line over it, and the set it maps to
        const auto [l, u] = aux_bounds(r);
        const Line line = aux_line(activations[k], l, u, options);
        // the slope map (+ 0.0: -0 times a zero slope is +0), then the interval
        const Tensor lo = line.offset - line.radius, hi = line.offset + line.radius;
        const Tensor middle = (lo + hi) * 0.5, reach = (hi - middle).maximum(middle - lo);
        r.c = line.slope.multiply(r.c) + 0.0 + middle;
        r.G = line.slope.multiply(r.G) + 0.0;
        r.GI = line.slope.multiply(r.GI) + 0.0;
        // the identity has no error
        if (activations[k] == Activation::identity) {
            if (errors) {
                errors->emplace_back();
            }
            continue;
        }
        if (errors) {
            errors->push_back(reach.data());
        }
        if (!options.use_approx_error) {
            continue;
        }
        // the error, as independent generators or as new factors
        const Tensor D = aux_error_columns(reach, keep_zero);
        const int64_t count = D.shape().back();
        if (errors_in_gi) {
            r.GI = Tensor::concat({r.GI, D}, -1);
            if (r.track) {
                r.gi_src.insert(r.gi_src.end(), std::size_t(count), -1);
            }
        } else {
            priv_new_factors(r, D);
        }
    }
    return r;
}


/// Whether any layer needs the rows tracked (an order above 1, a limit on the generators, or a
/// poly_method of another kind than a line).
bool aux_needs_tracking(const std::vector<Layer> &layers,
                        const std::vector<Activation> &activations, const NnOptions &options) {
    for (std::size_t k = 0; k < layers.size(); ++k) {
        if (aux_is_poly_layer(activations[k], aux_orders(options, k, layers[k].outputs()),
                              options)) {
            return true;
        }
    }
    return false;
}


/// The options of a set evaluation: an order is at least 1.
void aux_check_options(const NnOptions &options) {
    for (const std::vector<int> &layer : options.orders) {
        for (const int order : layer) {
            if (order < 1) {
                CORA_FAIL(Error::wrong_value,
                          "the order of a neuron must be at least 1, got " + std::to_string(order));
            }
        }
    }
    if (options.num_generators < 0) {
        CORA_FAIL(Error::wrong_value, "num_generators must not be negative, got " +
                                          std::to_string(options.num_generators));
    }
}

/// The shape of the elements of the outputs over X: that of a last convolution, and that of X for
/// activations that act entry by entry; empty for vectors.
Shape aux_output_shape(const std::vector<AnyLayer> &given, const Layer &last,
                       const PolyZonotope &X) {
    // a set of vectors stays one
    if (!X.tensor_elements()) {
        return {};
    }
    if (const Shape out = last.shape(true); out.size() > 1) {
        return out;
    }
    const auto entrywise = [](const AnyLayer &a) {
        return !a.is_linear() && !a.has_steps() && a.activation() != Activation::product &&
               a.activation() != Activation::group_sort;
    };
    return std::all_of(given.begin(), given.end(), entrywise) ? X.tensor_shape() : Shape();
}

/// The pairs P with new identifiers for the factors that the input set has not: the layers number
/// them after its own, which may be those of another set (#436).
PolyZonotope aux_new_factors(const PolyZonotope &P, const std::vector<int64_t> &known) {
    std::vector<int64_t> ids = P.ids();
    const auto added = [&known](int64_t id) {
        return std::find(known.begin(), known.end(), id) == known.end();
    };
    const std::vector<int64_t> fresh =
        PolyZonotope::fresh_ids(std::count_if(ids.begin(), ids.end(), added));
    auto next = fresh.begin();
    for (int64_t &id : ids) {
        if (added(id)) {
            id = *next++;
        }
    }
    return {P.center(),    P.generators(), P.independent_generators(),
            P.exponents(), std::move(ids), sets::detail::Verbatim{}};
}

/// The set of the pairs (x, N(x)) of X, collecting the errors of the activations if asked.
PolyZonotope aux_evaluate(const std::vector<Layer> &layers,
                          const std::vector<Activation> &activations, const PolyZonotope &X,
                          const NnOptions &options, std::vector<std::vector<double>> *errors) {
    // the rows that track their factors, if a layer is of order k
    if (aux_needs_tracking(layers, activations, options)) {
        const bool remove_gi = options.remove_gi.value_or(!options.add_approx_error_to_gi);
        const PolyZonotope Xs = remove_gi ? priv_restructured(X) : X;
        const Rows r = aux_layers(layers, activations, priv_tracked_rows(Xs),
                                  options.add_approx_error_to_gi, false, options, errors);
        return priv_joint(Xs, r);
    }
    const PrivColumns x(X);
    const Rows r = aux_layers(layers, activations, priv_rows(x.c, x.G, x.GI, X.exponents()),
                              options.add_approx_error_to_gi, false, options, errors);
    // the input rows keep their generators, and are zero in the generators the errors added
    const int64_t n = X.dim(), h = X.num_dependent(), q = x.GI.shape()[1];
    const Tensor zeros_G = x.c.zeros_like({n, r.G.shape()[1] - h});
    const Tensor zeros_GI = x.c.zeros_like({n, r.GI.shape()[1] - q});
    // the errors as new factors, which follow the old ones
    std::vector<int64_t> ids = X.ids();
    Exponents E = X.exponents();
    if (r.new_factors > 0) {
        priv_append_factors(E, ids, r.new_factors);
    }
    return priv_of_columns(Tensor::concat({x.c, r.c}, 0),
                           Tensor::concat({Tensor::concat({x.G, zeros_G}, 1), r.G}, 0),
                           Tensor::concat({Tensor::concat({x.GI, zeros_GI}, 1), r.GI}, 0), E, ids);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NeuralNetwork::evaluate are wrong.
void aux_check_inputs(const NeuralNetwork &self, const Tensor &x) {
    if (!(x.shape().size() == 2 && x.shape()[1] == self.input_dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the points must be rows (N, " +
                                                 std::to_string(self.input_dim()) +
                                                 "), got the shape " + shape_text(x.shape()));
    }
}

/// Raises if the inputs of NeuralNetwork::evaluate are wrong.
void aux_check_inputs(const NeuralNetwork &self, const Zonotope &X, const NnOptions &options) {
    if (!(X.dim() == self.input_dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the set has the dimension " +
                                                 std::to_string(X.dim()) + ", the network takes " +
                                                 std::to_string(self.input_dim()));
    }
    priv_check_elements(X, self.input_shape());
    if (!(options.poly_method == PolyMethod::singh ||
          options.poly_method == PolyMethod::regression)) {
        CORA_FAIL(Error::not_supported,
                  std::string("a zonotope takes the poly_method singh or regression"));
    }
}

/// Raises if the inputs of NeuralNetwork::evaluate_with_input are wrong.
void aux_check_inputs(const NeuralNetwork &self, const PolyZonotope &X) {
    if (!(X.dim() == self.input_dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the set has the dimension " +
                                                 std::to_string(X.dim()) + ", the network takes " +
                                                 std::to_string(self.input_dim()));
    }
    priv_check_elements(X, self.input_shape());
}

/// Raises if the inputs of NeuralNetwork::approx_errors are wrong.
void aux_check_approx_errors(const NeuralNetwork &self, const PolyZonotope &X) {
    if (!(X.dim() == self.input_dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the set has the dimension " +
                                                 std::to_string(X.dim()) + ", the network takes " +
                                                 std::to_string(self.input_dim()));
    }
}

} // namespace


// The rows ----------------------------------------------------------------------------------------

std::pair<Tensor, Tensor> priv_bounds(const PrivRows &r) { return aux_bounds(r); }

// the columns of a polynomial zonotope and the rows of a set
PrivColumns::PrivColumns(const PolyZonotope &X)
    : c(X.center().expand_dims(-1)), G(X.generators().matrix_transpose()),
      GI(X.independent_generators().matrix_transpose()) {}

PolyZonotope priv_of_columns(const Tensor &c, const Tensor &G, const Tensor &GI, Exponents E,
                             std::vector<int64_t> ids) {
    return {c.squeeze(-1), G.matrix_transpose(), GI.matrix_transpose(), std::move(E),
            std::move(ids)};
}

PrivRows priv_rows(const Tensor &c, const Tensor &G, const Tensor &GI, const Exponents &E) {
    PrivRows r;
    r.c = c;
    r.G = G;
    r.GI = GI;
    r.even = priv_even_mask(c, E);
    return r;
}

PrivLine priv_product_line(const Tensor &c, const Tensor &G, const Tensor &dr, bool outward) {
    const auto [ca, cb] = priv_halves(c, -1);
    const auto [Ga, Gb] = priv_halves(G, -1);
    Tensor ra, rb;
    if (dr.defined()) {
        std::tie(ra, rb) = priv_halves(dr, -1);
    }
    // the L1 radii of the rests x = G_a beta and y = G_b beta (the interval center's own factors)
    const auto plus = [&](const Tensor &t, const Tensor &r) { return r.defined() ? t + r : t; };
    const Tensor A = plus(Ga.abs().sum(1), ra), Bn = plus(Gb.abs().sum(1), rb);
    const Tensor zero = A.zeros_like(), one = A.ones_like();
    const Tensor both = A.greater(zero).multiply(Bn.greater(zero));
    const Tensor lam = Tensor::where(both, Bn.divide(Tensor::where(both, A, one)).sqrt(), one)
                           .maximum(numerics::kTiny);
    // x y = ((lam x + y / lam)^2 - (lam x - y / lam)^2) / 4 in [-D^2 / 4, S^2 / 4] for each lam
    const auto ends = [&](const Tensor &k) {
        const Tensor ke = k.expand_dims(1), inv = one.divide(k);
        Tensor S = (Ga.multiply(ke) + Gb.divide(ke)).abs().sum(1);
        Tensor D = (Ga.multiply(ke) - Gb.divide(ke)).abs().sum(1);
        if (dr.defined()) {
            const Tensor rest = ra.multiply(k) + rb.multiply(inv);
            S = S + rest;
            D = D + rest;
        }
        return std::pair{D.square() * -0.25, S.square() * 0.25};
    };
    const auto [lo1, hi1] = ends(one);
    const auto [lo2, hi2] = ends(lam);
    const Tensor lo = lo1.maximum(lo2), hi = hi1.minimum(hi2);
    // the rounding: 2 q + 16 ulps of the largest end (sums, squares), 16 of the centers' product
    const double q = double(G.shape()[1]) + 2.0, eps = machine_eps(c.dtype());
    const Tensor big = hi.maximum(lo.negative()), cc = ca.multiply(cb);
    Tensor widen = big * ((2.0 * q + 16.0) * eps) + cc.abs() * (16.0 * eps);
    if (outward) {
        // both scales' ends by the sizes of their sums: S or D itself may cancel
        const double rows = q - 2.0;
        const Tensor T1 = priv_rounded_up(rows + 10.0, A + Bn);
        const Tensor T2 = priv_rounded_up(rows + 10.0, A.multiply(lam) + Bn.divide(lam));
        widen = priv_rounding(2.0 * rows + 16.0, 4.0 * rows + 16.0,
                              T1.square() + T2.square() + cc.abs());
    }
    const Tensor offset = (lo + hi) * 0.5 - cc, radius = (hi - lo) * 0.5 + widen;
    return {Tensor::concat({cb, ca}, -1), Tensor::concat({offset, offset.zeros_like()}, -1),
            Tensor::concat({radius, radius.zeros_like()}, -1)};
}

PrivLine priv_line(Activation activation, const Tensor &l, const Tensor &u,
                   const NnOptions &options) {
    return aux_line(activation, l, u, options);
}


// The bounds beyond the float range ---------------------------------------------------------------

void priv_check_finite(const Tensor &l, const Tensor &u) {
    // one flag for the whole batch: a bound beyond the float range has no line
    const Tensor finite = l.isfinite().multiply(u.isfinite());
    if (finite.numel() > 0 && finite.reshape({finite.numel()}).min(0).item() < 1) {
        CORA_FAIL(Error::out_of_float_range, "a bound left the float range");
    }
}

bool priv_is_out_of_range(const std::exception &error) {
    // a cora::Error of the identifier of priv_check_finite's
    const auto *e = dynamic_cast<const Error *>(&error);
    return e && e->id() == Error::out_of_float_range;
}


// The lines of exp and the reciprocal ------------------------------------------------------------

PrivLine priv_exp_line(const Tensor &l, const Tensor &u) {
    const Tensor el = l.exp(), eu = u.exp(), width = u - l, zero = l.zeros_like();
    priv_check_finite(el, eu);

    // the chord's slope (e^l on a point); e^x - m x is convex, for any m >= 0 (priv_layers.h)
    const Tensor m =
        Tensor::where(width.greater(zero), (eu - el).divide(width.maximum(numerics::kTiny)), el)
            .maximum(zero);
    const auto g = [&](const Tensor &x) { return x.exp() - m.multiply(x); };
    // the least value over the line, m - m log m (g(l) for m = 0): the oracle's expChordRelaxation
    const Tensor hi = g(l).maximum(g(u));
    const Tensor pos = m.greater(zero), mp = Tensor::where(pos, m, m.ones_like()); // log finite
    const Tensor lo = Tensor::where(pos, m - m.multiply(mp.log()), g(l));
    // the radius widened by the rounding (16 ulps of the largest term)
    const Tensor big = eu + m.multiply(l.abs().maximum(u.abs()));
    return {m, (hi + lo) * 0.5, (hi - lo) * 0.5 + big * (16.0 * machine_eps(l.dtype()))};
}

PrivLine priv_reciprocal_line(const Tensor &l, const Tensor &u) {
    priv_check_finite(l, u);

    const Tensor one = l.ones_like(), lc = l.maximum(1.0), uc = u.maximum(1.0);
    // the chord's slope -1 / (l u) on [max(l, 1), max(u, 1)], the extremes as in priv_layers.h
    const Tensor m = one.divide(lc).multiply(one.divide(uc)).negative();
    const auto g = [&](const Tensor &x) { return one.divide(x.maximum(1.0)) - m.multiply(x); };
    const Tensor hi = g(l).maximum(g(u)).maximum(g(one.maximum(l).minimum(u)));
    // g rises up to 1, then is at least 2 sqrt(-m), 1 / x - m x's least (reciprocalRelaxation)
    const Tensor lo = g(l).minimum(m.negative().sqrt() * 2.0);
    // the radius widened by the rounding (16 ulps of the largest term)
    const Tensor big = one + m.abs().multiply(l.abs().maximum(u.abs()));
    return {m, (hi + lo) * 0.5, (hi - lo) * 0.5 + big * (16.0 * machine_eps(l.dtype()))};
}

PrivLine priv_inverse_line(const Tensor &l, const Tensor &u) {
    // 1 / x for x > 0 only: a bound at or below 0 (or NaN) has no line
    const Tensor positive = l.zeros_like().less(l);
    if (positive.numel() > 0 && positive.reshape({positive.numel()}).min(0).item() < 1) {
        CORA_FAIL(Error::out_of_float_range, "a bound left the float range");
    }
    const Tensor one = l.ones_like(), il = one.divide(l), iu = one.divide(u);
    // the chord's slope -1 / (l u); g convex: at most g(l) or g(u), at least 2 sqrt(-m)
    const Tensor m = il.multiply(iu).negative();
    priv_check_finite(il, m);
    const auto g = [&](const Tensor &x) { return one.divide(x) - m.multiply(x); };
    const Tensor hi = g(l).maximum(g(u)), lo = m.negative().sqrt() * 2.0;
    // the radius widened by the rounding (16 ulps of the largest term, 1 / l + |m| u = 2 / l)
    return {m, (hi + lo) * 0.5, (hi - lo) * 0.5 + il * (32.0 * machine_eps(l.dtype()))};
}

// The lines of sign, the square and the cube ------------------------------------------------------

PrivLine priv_sign_line(const Tensor &l, const Tensor &u) {
    // slope 0 between sign(l) and sign(u) (exact: the values are halves)
    const Tensor lo = l.sign(), hi = u.sign();
    return {l.zeros_like(), (lo + hi) * 0.5, (hi - lo) * 0.5};
}

PrivLine priv_square_line(const Tensor &l, const Tensor &u) {
    // x^2 - (l + u) x is (l - x)(u - x) - l u: -l u at the ends, -m^2 at the middle m
    const Tensor slope = l + u, m = slope * 0.5, lu = l.multiply(u), m2 = m.square();
    const Tensor offset = (lu + m2) * -0.5;
    // the radius (m^2 - l u) / 2 = (u - l)^2 / 8, widened by the rounding (8 ulps of max x^2)
    const Tensor big = l.square().maximum(u.square());
    const Tensor radius = (u - l).square() * 0.125 + big * (8.0 * machine_eps(l.dtype()));
    return {slope, offset, radius};
}

PrivLine priv_cube_line(const Tensor &l, const Tensor &u) {
    const Tensor big = l.abs().maximum(u.abs()), big3 = big.square().multiply(big);
    priv_check_finite(big3, big3);

    // the chord's slope; x^3 - m x is extreme at the ends and at +-sqrt(m / 3) clamped into [l, u]
    const Tensor m = (l.square() + l.multiply(u)) + u.square();
    const auto g = [&](const Tensor &x) { return x.square().multiply(x) - m.multiply(x); };
    const Tensor s = (m * (1.0 / 3.0)).sqrt();
    const Tensor gl = g(l), gu = g(u), gp = g(s.maximum(l).minimum(u)),
                 gn = g(s.negative().maximum(l).minimum(u));
    const Tensor hi = gl.maximum(gu).maximum(gp.maximum(gn));
    const Tensor lo = gl.minimum(gu).minimum(gp.minimum(gn));
    // the radius widened by the rounding (16 ulps of the largest terms, |x^3| + |m x| <= 4 big^3)
    return {m, (hi + lo) * 0.5, (hi - lo) * 0.5 + big3 * (64.0 * machine_eps(l.dtype()))};
}


Tensor priv_even_mask(const Tensor &like, const Exponents &E) {
    std::vector<double> even;
    for (const std::vector<int> &column : E) {
        even.push_back(std::all_of(column.begin(), column.end(), [](int e) { return e % 2 == 0; })
                           ? 1.0
                           : 0.0);
    }
    return Tensor::like(like, even, {1, static_cast<int64_t>(even.size())});
}


// ===========================================  MAIN  =========================================== //

// The sigmoid -------------------------------------------------------------------------------------

Tensor priv_sigmoid_lower(const Tensor &x) {
    // 1. the value from below
    return aux_sigmoid_lo(x);
}

Tensor priv_sigmoid_upper(const Tensor &x) {
    // 1. the value from above
    return aux_sigmoid_hi(x);
}

PrivLine priv_sigmoid_line(const Tensor &m, const Tensor &l, const Tensor &u) {
    // 1. the line at the slope, by the extremum
    return aux_line_sigmoid_extremum(m, l, u);
}


// Points ------------------------------------------------------------------------------------------

Tensor NeuralNetwork::evaluate(const Tensor &x) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, x);
    }

    // 1. the points through the layers, in plain floating point
    return priv_evaluate_points(pairs_.layers, pairs_.activations, is_chain(), x);
}


// Sets --------------------------------------------------------------------------------------------

Zonotope NeuralNetwork::evaluate(const Zonotope &X, const NnOptions &options) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, X, options);
    }

    // 1. a matrix zonotope enters as the zonotope of its entries
    if (X.elem_rank() == 2) {
        return evaluate(with_tensor_shape(X, Shape{X.dim()}), options);
    }

    // 2. no dependent generators: those of a zonotope are independent
    const Tensor none = X.generators().matrix_transpose().slice(-1, 0, 0);
    // 3. the layers on the set; a zero generator stays for an exact neuron
    const Rows r = aux_layers(
        pairs_.layers, pairs_.activations,
        priv_rows(X.center().expand_dims(-1), none, X.generators().matrix_transpose(), {}), true,
        true, options);
    // 4. the output set
    if (const Shape out = pairs_.layers.back().shape(true); out.size() > 1) {
        return with_tensor_shape(Zonotope(r.c.squeeze(-1), r.GI.matrix_transpose()), out);
    }
    // 5. of vectors
    return Zonotope(r.c.squeeze(-1), r.GI.matrix_transpose());
}

Zonotope NeuralNetwork::evaluate_with_input(const Zonotope &X, const NnOptions &options) const {
    // check inputs
    InputChecks checks;

    // 1. the generators of a zonotope are independent: no dependent ones
    const Tensor none = X.generators().slice(-2, 0, 0);
    // 2. the options of the pair evaluation
    NnOptions opt = options;
    // 3. the independent generators on the error
    opt.add_approx_error_to_gi = true;
    // 4. the pairs of the polynomial zonotope
    const PolyZonotope joint =
        evaluate_with_input(PolyZonotope(X.center(), none, X.generators(), {}, {}), opt);
    // 5. the independent part of the pairs
    return Zonotope(joint.center(), joint.independent_generators());
}

PolyZonotope NeuralNetwork::evaluate_with_input(const PolyZonotope &X,
                                                const NnOptions &options) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, X);
    }

    // 1. the options are valid, and the layers run on the set
    aux_check_options(options);
    // 2. the layers on the set
    const PolyZonotope pairs = aux_evaluate(pairs_.layers, pairs_.activations, X, options, nullptr);
    // 3. the factors of the errors are no other set's
    return aux_new_factors(pairs, X.ids());
}

std::vector<std::vector<double>> NeuralNetwork::approx_errors(const PolyZonotope &X,
                                                              const NnOptions &options) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_approx_errors(*this, X);
    }

    // 1. the options are valid
    aux_check_options(options);
    // 2. the errors of the activations
    std::vector<std::vector<double>> errors;
    // 3. the layers collecting the errors
    aux_evaluate(pairs_.layers, pairs_.activations, X, options, &errors);
    // 4. the errors
    return errors;
}

PolyZonotope NeuralNetwork::evaluate(const PolyZonotope &X, const NnOptions &options) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, X);
    }

    // 1. the pairs of the inputs and outputs
    const PolyZonotope joint = evaluate_with_input(X, options);
    // 2. the dimensions of the pairs
    const int64_t n = input_dim(), m = output_dim();
    // 3. the output rows of the pairs
    PolyZonotope Y(joint.center().slice(0, n, n + m), joint.generators().slice(-1, n, n + m),
                   joint.independent_generators().slice(-1, n, n + m), joint.exponents(),
                   joint.ids());
    // 4. with the shape of the elements
    return with_tensor_shape(std::move(Y), aux_output_shape(layers_, pairs_.layers.back(), X));
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
