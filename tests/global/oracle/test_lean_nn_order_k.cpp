// test_lean_nn_order_k - the layers of order k against the CORALean oracle, bit for bit
//
// The powers of one neuron (priv_eval_poly) against polyZonotope.evalPowers at orders 1 to 5; the
// layer of order k (priv_layer_poly, the errors as independent generators) against the oracle's
// layer "poly" at every poly_method (the largest set in the long tier), the neurons at one order or
// at several; NeuralNetwork::evaluate with the orders of NnOptions (one for all neurons, one per
// neuron, a count that fits neither: the largest). The fits and their errors are data to the
// layer: the oracle's own range of every neuron, compared with priv_bounds, is where the test fits
// it. The errors of relu, sigmoid and tanh (priv_poly_error) against nnLayer.polyError.

// Authors:       Claude Opus 5.5, Claude Opus 5.6, Claude Sonnet 5.6
// Written:       16-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// ORACLE: nn/layers/nonlinear/@nnActivationLayer/evaluatePolyZonotopeNeuron.m
// ORACLE: nn/layers/nonlinear/@nnActivationLayer/evaluatePolyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/nonlinear/sigmoid.h"
#include "cora/nn/layer/nonlinear/tanh.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "nn/neural_network/private/priv_activation_poly.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_poly_power.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The shape of a random set: n dimensions, h dependent generators over p factors, q independent.
struct Dims {
    int64_t n, h, p, q;
};

/// A random set with exponents 0..2 (none constant), every third column repeating an earlier one.
PolyZonotope aux_set(oracle::Random &rnd, const Dims &s) {
    Exponents E;
    for (int64_t l = 0; l < s.h; ++l) {
        std::vector<int> col(std::size_t(s.p), 0);
        for (int &e : col) {
            e = static_cast<int>(rnd.uniform(0, 3));
        }
        if (std::all_of(col.begin(), col.end(), [](int e) { return e == 0; })) {
            col[0] = 1;
        }
        E.push_back(l % 3 == 2 ? E[std::size_t(l - 2)] : col);
    }
    std::vector<int64_t> id(std::size_t(s.p));
    for (int64_t i = 0; i < s.p; ++i) {
        id[std::size_t(i)] = i + 1;
    }
    // small generators, so that the powers stay in range; the draws of CORA's columns, as rows
    const Tensor c = rnd.point(s.n), G = rnd.matrix(s.n, s.h) * 0.5,
                 GI = rnd.matrix(s.n, s.q) * 0.25;
    return {c, G.matrix_transpose(), GI.matrix_transpose(), E, id, cora::sets::detail::Verbatim{}};
}

/// Row i of an (n, m) tensor.
std::vector<double> aux_row(const Tensor &T, int64_t i) {
    const int64_t m = T.shape()[1];
    const std::vector<double> data = T.data();
    return {data.begin() + i * m, data.begin() + (i + 1) * m};
}

/// The (n, m) tensor of n rows of m entries.
Tensor aux_tensor(const std::vector<std::vector<double>> &rows, int64_t m) {
    std::vector<double> data;
    for (const std::vector<double> &row : rows) {
        data.insert(data.end(), row.begin(), row.end());
    }
    return Tensor::from_data(data, {int64_t(rows.size()), m});
}

/// The coefficients (n, k + 1) lowest degree first, of lists highest first padded to degree k.
Tensor aux_lowest_first(const std::vector<std::vector<double>> &highest_first, int k) {
    std::vector<std::vector<double>> rows;
    for (const std::vector<double> &a : highest_first) {
        std::vector<double> row(a.rbegin(), a.rend());
        row.resize(std::size_t(k) + 1, 0.0);
        rows.push_back(row);
    }
    return aux_tensor(rows, k + 1);
}

/// Whether row j of an (m, n) tensor is zero.
bool aux_zero_row(const std::vector<double> &data, int64_t n, int64_t j) {
    for (int64_t i = 0; i < n; ++i) {
        if (data[std::size_t(j * n + i)] != 0.0) {
            return false;
        }
    }
    return true;
}

/// The rows of an (m, n) tensor that are kept.
Tensor aux_rows_kept(const Tensor &T, const std::vector<int64_t> &kept) {
    const int64_t n = T.shape()[1];
    const std::vector<double> data = T.data();
    std::vector<double> out;
    for (const int64_t j : kept) {
        out.insert(out.end(), data.begin() + j * n, data.begin() + (j + 1) * n);
    }
    return Tensor::from_data(out, {int64_t(kept.size()), n});
}

/// The oracle's set without its zero generators, dependent (with their exponents) and independent.
PolyZonotope aux_nonzero(const PolyZonotope &P) {
    const int64_t n = P.dim(), h = P.generators().shape()[0];
    const int64_t q = P.independent_generators().shape()[0];
    const std::vector<double> g = P.generators().data(), gi = P.independent_generators().data();
    // the dependent columns that are not zero, then the independent ones
    std::vector<int64_t> keep_g, keep_gi;
    Exponents E;
    for (int64_t j = 0; j < h; ++j) {
        if (!aux_zero_row(g, n, j)) {
            keep_g.push_back(j);
            E.push_back(P.exponents()[std::size_t(j)]);
        }
    }
    for (int64_t j = 0; j < q; ++j) {
        if (!aux_zero_row(gi, n, j)) {
            keep_gi.push_back(j);
        }
    }
    return {P.center(),
            aux_rows_kept(P.generators(), keep_g),
            aux_rows_kept(P.independent_generators(), keep_gi),
            E,
            P.ids(),
            cora::sets::detail::Verbatim{}};
}

/// The set without its zero generators, the dependent ones sorted by their exponents (evaluate puts
/// those of the input first).
PolyZonotope aux_by_exponents(const PolyZonotope &P) {
    const PolyZonotope X = aux_nonzero(P);
    std::vector<int64_t> order(X.exponents().size());
    std::iota(order.begin(), order.end(), int64_t(0));
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return X.exponents()[std::size_t(a)] < X.exponents()[std::size_t(b)];
    });
    Exponents E;
    for (const int64_t j : order) {
        E.push_back(X.exponents()[std::size_t(j)]);
    }
    return {X.center(), aux_rows_kept(X.generators(), order), X.independent_generators(), E,
            X.ids(),    cora::sets::detail::Verbatim{}};
}

/// CORA.cpp's powers of every row of the set, as one set: priv_eval_poly row by row.
PolyZonotope aux_powers(const PolyZonotope &P, const std::vector<std::vector<double>> &coeffs) {
    const int64_t n = P.dim();
    const int k = int(coeffs[0].size()) - 1;
    const int64_t h = P.num_dependent(), q = P.independent_generators().shape()[0];
    const int64_t dep = priv_power_dep_size(h, k), ind = priv_power_ind_size(h, q, k);
    // CORA's columns: row i holds coordinate i of every generator
    const Tensor Gc = P.generators().matrix_transpose(),
                 GIc = P.independent_generators().matrix_transpose();
    // each row through its polynomial
    std::vector<double> c;
    std::vector<std::vector<double>> G, GI;
    for (int64_t i = 0; i < n; ++i) {
        const PrivNeuron y = priv_eval_poly(P.center().data()[std::size_t(i)], aux_row(Gc, i),
                                            aux_row(GIc, i), coeffs[std::size_t(i)]);
        c.push_back(y.c);
        G.push_back(y.G);
        GI.push_back(y.GI);
    }
    return {Tensor::from_data(c, {n}),
            aux_tensor(G, dep).matrix_transpose(),
            aux_tensor(GI, ind).matrix_transpose(),
            priv_power_exponents(P.exponents(), k),
            P.ids(),
            cora::sets::detail::Verbatim{}};
}

/// Random coefficients of degree k, highest first, one list per row.
std::vector<std::vector<double>> aux_coeffs(oracle::Random &rnd, int64_t n, int k) {
    std::vector<std::vector<double>> out(static_cast<std::size_t>(n));
    for (std::vector<double> &a : out) {
        for (int j = 0; j <= k; ++j) {
            a.push_back(rnd.uniform(-1.0, 1.0));
        }
    }
    return out;
}

/// The tracked rows of a set, as evaluate.cpp's layers of order k take them.
PrivRows aux_rows(const PolyZonotope &X) {
    PrivRows r;
    // CORA's columns, one row per neuron
    r.c = X.center().expand_dims(-1);
    r.G = X.generators().matrix_transpose();
    r.GI = X.independent_generators().matrix_transpose();
    r.even = priv_even_mask(r.c, X.exponents());
    r.track = true;
    r.E = X.exponents();
    r.ids = X.ids();
    r.last_id = *std::max_element(r.ids.begin(), r.ids.end());
    for (int64_t j = 0; j < r.GI.shape()[1]; ++j) {
        r.gi_src.push_back(j);
    }
    return r;
}

/// The oracle's layer "poly" of the activation on the set: the fit of every neuron's order over
/// its range, and the error of the fit.
lean::NnLayer aux_fits(const PolyZonotope &X, Activation activation, const std::vector<int> &orders,
                       PolyMethod method) {
    std::vector<std::vector<double>> coeffs;
    std::vector<double> d;
    int degree = 1;
    const auto [lower, upper] = lean::input_range(lean::PolyZonotope(X));
    const std::vector<double> l = lower.data(), u = upper.data();
    for (std::size_t i = 0; i < orders.size(); ++i) {
        const PrivApprox fit = priv_approx_poly(activation, l[i], u[i], orders[i], method);
        coeffs.push_back(fit.coeffs);
        d.push_back(fit.d);
        degree = std::max(degree, int(fit.coeffs.size()) - 1);
    }
    return lean::NnLayer::poly(aux_lowest_first(coeffs, degree),
                               Tensor::from_data(d, {int64_t(d.size()), 1}));
}

/// The layer of order k on the set in CORA.cpp and in the oracle.
void aux_check_layer(const PolyZonotope &X, Activation activation, const std::vector<int> &orders,
                     PolyMethod method, const std::string &label) {
    const NnOptions options{.poly_method = method};
    PrivRows r = aux_rows(X);
    const auto [l, u] = priv_bounds(r);
    const auto [ref_l, ref_u] = lean::input_range(lean::PolyZonotope(X));
    oracle::check(label + ", the lower ends of the ranges", l, ref_l);
    oracle::check(label + ", the upper ends of the ranges", u, ref_u);
    std::vector<double> d;
    priv_layer_poly(r, activation, orders, true, options, &d);
    const PolyZonotope mine(r.c.squeeze(-1), r.G.matrix_transpose(), r.GI.matrix_transpose(), r.E,
                            r.ids, cora::sets::detail::Verbatim{});
    const lean::NnLayer layer = aux_fits(X, activation, orders, method);
    const PolyZonotope theirs = lean::evaluate_layer(layer, lean::PolyZonotope(X)).gather();
    oracle::check(label, mine, lean::PolyZonotope(aux_nonzero(theirs)));
    oracle::check(label + ", the errors", Tensor::from_data(d, {int64_t(d.size()), 1}), layer.b);
}

/// NeuralNetwork::evaluate of one layer W x + b and the activation with the orders given in the
/// options, against the oracle's layers at the orders `expected` of the neurons.
void aux_check_network(oracle::Random &rnd, const PolyZonotope &X, Activation activation,
                       const std::vector<int> &given, const std::vector<int> &expected,
                       PolyMethod method, const std::string &label) {
    const auto m = int64_t(expected.size());
    const Tensor W = rnd.matrix(m, X.dim()) * 0.5, b = rnd.point(m);
    const AnyLayer layer = activation == Activation::relu      ? AnyLayer(ReLU())
                           : activation == Activation::sigmoid ? AnyLayer(Sigmoid())
                                                               : AnyLayer(Tanh());
    NnOptions options{.poly_method = method};
    options.orders = {given};
    const PolyZonotope mine = NeuralNetwork({Linear(W, b), layer}).evaluate(X, options);
    // the oracle's set before the activation, without the zero generators of the bias
    const PolyZonotope Y = aux_nonzero(
        lean::evaluate_layer(lean::NnLayer::linear(W, b), lean::PolyZonotope(X)).gather());
    const lean::NnLayer poly = aux_fits(Y, activation, expected, method);
    const PolyZonotope theirs = lean::evaluate_layer(poly, lean::PolyZonotope(Y)).gather();
    const std::vector<double> errors =
        NeuralNetwork({Linear(W, b), layer}).approx_errors(X, options)[0];
    oracle::check(label + ", the errors", Tensor::from_data(errors, {m, 1}), poly.b);
    oracle::check(label, aux_by_exponents(mine), lean::PolyZonotope(aux_by_exponents(theirs)));
}

/// A line before a layer of order 2: the errors of the line are independent generators of the
/// tracked rows, which the second layer reads.
void aux_check_line_then_order(oracle::Random &rnd, const PolyZonotope &X) {
    const Tensor W = rnd.matrix(2, X.dim()), V = rnd.matrix(2, 2), zero = Tensor::zeros({2});
    NnOptions options{.poly_method = PolyMethod::singh};
    options.orders = {{1}, {2}};
    const PolyZonotope mine =
        NeuralNetwork({Linear(W, zero), ReLU(), Linear(V, zero), ReLU()}).evaluate(X, options);
    // the oracle's set before the second activation
    PolyZonotope Y = X;
    for (const lean::NnLayer &layer :
         {lean::NnLayer::linear(W, zero), lean::NnLayer::relu(), lean::NnLayer::linear(V, zero)}) {
        Y = aux_nonzero(lean::evaluate_layer(layer, lean::PolyZonotope(Y)).gather());
    }
    const lean::NnLayer poly = aux_fits(Y, Activation::relu, {2, 2}, PolyMethod::singh);
    const PolyZonotope theirs = lean::evaluate_layer(poly, lean::PolyZonotope(Y)).gather();
    oracle::check("a line, then order 2", aux_by_exponents(mine),
                  lean::PolyZonotope(aux_by_exponents(theirs)));
}

/// priv_poly_error of random fits of the order over random ranges, each at its own cells, against
/// the oracle's op; every sign of the range, and a point.
void aux_check_errors(oracle::Random &rnd, Activation activation, const std::string &name,
                      int order) {
    const std::vector<std::pair<double, double>> ends = {
        {-1.0 - rnd.uniform(0, 2), 1.0 + rnd.uniform(0, 2)},
        {rnd.uniform(0.1, 1.0), rnd.uniform(1.5, 3.0)},
        {rnd.uniform(-3.0, -1.5), rnd.uniform(-1.0, -0.1)},
        {0.5, 0.5}};
    for (const auto &[l, u] : ends) {
        for (const int cells : {1, 64, 1024}) {
            const std::vector<double> fit = aux_coeffs(rnd, 1, order)[0];
            const PrivApprox mine = priv_poly_error(activation, fit, l, u, cells);
            const auto [coeffs, d] = lean::poly_error(name, aux_lowest_first({fit}, order),
                                                      Tensor::from_data({l}, {1, 1}),
                                                      Tensor::from_data({u}, {1, 1}), cells);
            const std::string label = name + " order " + std::to_string(order);
            oracle::check(label + ", the fit moved", aux_lowest_first({mine.coeffs}, order),
                          coeffs);
            oracle::check(label + ", the error", Tensor::from_data({mine.d}, {1, 1}), d);
        }
    }
}

/// The error of a bound beyond the floats is recognized, and no other.
void aux_check_out_of_range() {
    const auto recognized = [](const auto &throwing) {
        try {
            throwing();
        } catch (const std::exception &error) {
            return priv_is_out_of_range(error);
        }
        return false;
    };
    const Tensor one = Tensor::ones({1, 1}), infinite = one.divide(one * 0.0);
    test::check(recognized([&] { priv_check_finite(one, infinite); }), "a bound beyond the floats");
    test::check(!recognized([&] { one.reshape({2}); }), "another error of CORA");
    test::check(!recognized([] { throw std::runtime_error("a bound left the float range"); }),
                "an error that is not CORA's");
}

/// The shapes the ops are tried on.
const std::vector<Dims> kDims = {{1, 1, 1, 0}, {2, 2, 2, 1}, {2, 4, 2, 0}, {3, 3, 3, 2}};

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    // the powers of every row, orders 1 to 5
    oracle::run("polyZonotope.evalPowers", [](oracle::Random &rnd) {
        for (const Dims &s : kDims) {
            for (int k = 1; k <= 5; ++k) {
                const PolyZonotope P = aux_set(rnd, s);
                const std::vector<std::vector<double>> a = aux_coeffs(rnd, s.n, k);
                oracle::check("order " + std::to_string(k), aux_powers(P, a),
                              lean::PolyZonotope(P).eval_powers(aux_lowest_first(a, k)));
            }
        }
    });

    // the layer at every method and activation, one order for all neurons and mixed orders
    oracle::run("nnLayer.evaluatePolyZonotope", [](oracle::Random &rnd) {
        const std::vector<PolyMethod> methods = {PolyMethod::regression,
                                                 PolyMethod::ridge_regression, PolyMethod::taylor,
                                                 PolyMethod::bernstein, PolyMethod::throw_catch};
        // the largest set in the long tier (the oracle takes a minute for its layers)
        std::vector<Dims> dims(kDims.begin(), kDims.end() - 1);
        if (test::long_tier()) {
            dims = kDims;
        }
        for (const Dims &s : dims) {
            for (const Activation a : {Activation::sigmoid, Activation::tanh, Activation::relu}) {
                for (const PolyMethod m : methods) {
                    // CORA has no Taylor series and no throw-catch fit of the ReLU
                    if (a == Activation::relu &&
                        (m == PolyMethod::taylor || m == PolyMethod::throw_catch)) {
                        continue;
                    }
                    const PolyZonotope X = aux_set(rnd, s);
                    std::vector<int> mixed(std::size_t(s.n));
                    for (int64_t i = 0; i < s.n; ++i) {
                        mixed[std::size_t(i)] = 2 + int(i % 3);
                    }
                    aux_check_layer(X, a, std::vector<int>(std::size_t(s.n), 3), m, "order 3");
                    aux_check_layer(X, a, mixed, m, "orders 2 to 4");
                }
            }
        }
    });

    // the network with the orders of its options, every generator of an odd exponent
    oracle::run("nnLayer.evaluatePolyZonotope", [](oracle::Random &rnd) {
        const Exponents E{{2, 1}, {1, 1}, {0, 3}};
        // the other activations in the long tier (the oracle takes 5 s for a network)
        std::vector<Activation> activations = {Activation::sigmoid};
        if (test::long_tier()) {
            activations = {Activation::sigmoid, Activation::tanh, Activation::relu};
        }
        for (const Activation a : activations) {
            const Tensor c = rnd.point(2), G = rnd.matrix(3, 2) * 0.4, GI = rnd.matrix(2, 2) * 0.1;
            const PolyZonotope X(c, G, GI, E, {1, 2});
            const auto check = [&](const std::vector<int> &given, const std::vector<int> &expected,
                                   PolyMethod m, const std::string &label) {
                aux_check_network(rnd, X, a, given, expected, m, label);
            };
            aux_check_line_then_order(rnd, X);
            check({2}, {2, 2, 2}, PolyMethod::regression, "network of order 2");
            check({2, 3}, {3, 3, 3}, PolyMethod::regression, "network of the largest order");
            // a method that is not a line goes this way at order 1 as well
            check({}, {1, 1, 1}, PolyMethod::bernstein, "network of order 1");
            check({2, 3, 4}, {2, 3, 4}, PolyMethod::regression, "network of an order per neuron");
        }
    });

    // nnLayer.polyError, orders 1 to 5; no dot in the name, as ping does not list the served op
    oracle::run("poly error of relu sigmoid tanh", [](oracle::Random &rnd) {
        for (int k = 1; k <= 5; ++k) {
            aux_check_errors(rnd, Activation::relu, "relu", k);
            aux_check_errors(rnd, Activation::sigmoid, "sigmoid", k);
            aux_check_errors(rnd, Activation::tanh, "tanh", k);
        }
    });

    // a Taylor polynomial is no line
    const Tensor end = Tensor::eye(1);
    const NnOptions taylor{.poly_method = PolyMethod::taylor};
    test::check(test::raises([&] { priv_line(Activation::relu, end * -1.0, end, taylor); },
                             Error::not_supported),
                "the line of a Taylor polynomial");
    aux_check_out_of_range();
    return test::finish("lean nn order k");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
