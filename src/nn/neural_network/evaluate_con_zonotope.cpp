// evaluate_con_zonotope - the network on a constrained zonotope (identity and ReLU layers)
//
// The set becomes a star set c + G x with C x <= d and l <= x <= u: a particular solution of A x =
// b plus the null space of A. A linear or elementwise affine layer maps c and G. A ReLU is taken
// neuron by neuron on [lo, up], the bounds of the neuron by the box of the factors
// (options.bound_approx) or two linear programs (proved by linprog, unchecked the
// solver's optima, the factor ranges too; where a program gives none, the box): a neuron that is
// never positive is zeroed, an unstable one becomes a new factor y in [0, up] with the triangle's
// constraints y >= 0, y >= g x + c, y <= up / (up - lo) (g x + c - lo). The star set returns to a
// constrained zonotope: rows that bound one factor become its box, the others equalities with a
// slack factor each (docs/cora-differences.md). A set proved infeasible is the empty set. Raises
// Error::dimension_mismatch for a wrong input dimension, Error::not_supported for a batch of
// sets, a graph of layers or an activation other than the identity and the ReLU, and
// Error::out_of_float_range where the star set or the bounds of a neuron overflow.
//
// Syntax:
//           ConZonotope Y = nn.evaluate_con_zonotope(X);
//           nn.evaluate_con_zonotope(X, options);
//
// Inputs:
//           nn - the network, a chain of identity and ReLU layers
//           X - the input set, a single constrained zonotope of the network's input dimension
//           options - NnOptions, optional; bound_approx (default true) takes the bounds of a neuron
//             from the box of the factors instead of two linear programs
//
// Outputs:
//           Y - a constrained zonotope that contains the network's outputs on X
//
// See also: neural_network.h, evaluate.cpp, con_zonotope.h
//
// References:
//    [1] S. Bak, H.-D. Tran, K. Hobbs, T. T. Johnson. "Improved geometric path enumeration for
//        verifying ReLU neural networks", CAV 2020.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       23-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: nn/layers/nonlinear/@nnActivationLayer/evaluateConZonotope.m
// CORA.cpp: coracpp/nn/con_zonotope_star

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "global/blocks.h"
#include "global/format.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The star set ------------------------------------------------------------------------------------

/// The star set c + G x (G (n, k)), C x <= d (C (r, k)), l <= x <= u, row-major on the host.
struct Star {
    std::size_t n = 0, k = 0;
    std::vector<double> c, G, C, d, l, u;
    std::size_t rows() const { return d.size(); }
};

/// Raises if an entry is Inf or NaN: neither proves an empty set or bounds a neuron.
void aux_check_finite(std::initializer_list<const std::vector<double> *> values) {
    for (const std::vector<double> *entries : values) {
        for (const double v : *entries) {
            if (!std::isfinite(v)) {
                CORA_FAIL(Error::out_of_float_range,
                          "the constrained zonotope left the float range");
            }
        }
    }
}

/// Whether row a of C has one nonzero entry, equal to sign (at column col).
bool aux_unit_row(const Star &S, std::size_t a, double sign, std::size_t &col) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < S.k; ++i) {
        if (S.C[a * S.k + i] != 0.0) {
            ++count;
            col = i;
        }
    }
    return count == 1 && S.C[a * S.k + col] == sign;
}

/// The program over C x <= d with every row +-x_i <= d as a bound of x_i: the same set, of which
/// linprog pays the residual with the bound where it would repair a row's to exactly 0
/// (which fails for tiny generators).
LinProg aux_bounds_program(const Star &S) {
    const double inf = std::numeric_limits<double>::infinity();
    LinProg lp;
    lp.n = int(S.k);
    lp.lb.assign(S.k, -inf);
    lp.ub.assign(S.k, inf);
    for (std::size_t a = 0; a < S.rows(); ++a) {
        std::size_t col = 0;
        if (aux_unit_row(S, a, 1.0, col)) {
            lp.ub[col] = std::min(lp.ub[col], S.d[a]);
        } else if (aux_unit_row(S, a, -1.0, col)) {
            lp.lb[col] = std::max(lp.lb[col], -S.d[a]);
        } else {
            lp.Aineq.insert(lp.Aineq.end(), S.C.begin() + std::ptrdiff_t(a * S.k),
                            S.C.begin() + std::ptrdiff_t((a + 1) * S.k));
            lp.bineq.push_back(S.d[a]);
        }
    }
    return lp;
}

/// A proved lower bound of f'x over C x <= d (x free; linprog): NaN if the set is proved
/// empty (only then), -Inf where no bound is proved.
double aux_minimum(const std::vector<double> &f, const Star &S) {
    if (S.k == 0) {
        return 0.0;
    }
    LinProg lp;
    lp.n = int(S.k);
    lp.Aineq = S.C;
    lp.bineq = S.d;
    LinProgResult q = linprog(lp, {f}).front();
    // nothing proved from the rows: once more with the unit rows as bounds
    if (!q.empty && q.lower == -std::numeric_limits<double>::infinity()) {
        q = linprog(aux_bounds_program(S), {f}).front();
    }
    if (q.empty) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::isnan(q.lower) ? -std::numeric_limits<double>::infinity() : q.lower;
}

/// The star set of a constrained zonotope; false if its factors have no point (empty set).
bool aux_star(const ConZonotope &X, Star &S) {
    const int64_t m = X.nr_generators(), n = X.dim();
    const Tensor Gt = X.generators().matrix_transpose();
    S.n = std::size_t(n);
    if (X.A().shape()[X.A().ndim() - 2] == 0) {
        // the factors in the unit box
        S.k = std::size_t(m);
        S.c = X.c().data();
        S.G = Gt.data();
        S.C.assign(std::size_t(2 * m * m), 0.0);
        for (int64_t i = 0; i < m; ++i) {
            S.C[std::size_t(i * m + i)] = 1.0;
            S.C[std::size_t((m + i) * m + i)] = -1.0;
        }
        S.d.assign(std::size_t(2 * m), 1.0);
        S.l.assign(std::size_t(m), -1.0);
        S.u.assign(std::size_t(m), 1.0);
        return true;
    }
    // without generators the constraints are rows 0 = b: the set is empty unless b is zero
    if (m == 0) {
        S.k = 0;
        S.c = X.c().data();
        for (const double v : X.b().data()) {
            if (v != 0.0) {
                return false;
            }
        }
        return true;
    }
    // the factors p + T y of the constraints, y free in the box rows [T; -T] y <= [1 - p; 1 + p]
    const Tensor p = X.A().pinv().matmul(X.b().expand_dims(-1));
    const Tensor T = null_space(X.A());
    S.k = std::size_t(T.shape()[1]);
    const std::vector<double> t = T.data(), pv = p.data();
    S.C.resize(std::size_t(2 * m) * S.k);
    S.d.resize(std::size_t(2 * m));
    for (std::size_t i = 0; i < std::size_t(m); ++i) {
        S.d[i] = 1.0 - pv[i];
        S.d[std::size_t(m) + i] = 1.0 + pv[i];
        for (std::size_t j = 0; j < S.k; ++j) {
            S.C[i * S.k + j] = t[i * S.k + j];
            S.C[(std::size_t(m) + i) * S.k + j] = -t[i * S.k + j];
        }
    }
    S.c = (X.c().expand_dims(-1) + Gt.matmul(p)).squeeze(-1).data();
    S.G = Gt.matmul(T).data();
    aux_check_finite({&S.c, &S.G, &S.C, &S.d});
    // the range of every factor
    S.l.resize(S.k);
    S.u.resize(S.k);
    for (std::size_t j = 0; j < S.k; ++j) {
        std::vector<double> f(S.k, 0.0);
        f[j] = 1.0;
        S.l[j] = aux_minimum(f, S);
        f[j] = -1.0;
        S.u[j] = -aux_minimum(f, S);
        // no proof: y = T' (xi - p) with |xi| <= 1, as T is orthonormal and p orthogonal to it
        double reach = 0.0;
        for (std::size_t i = 0; i < std::size_t(m); ++i) {
            reach += std::abs(t[i * S.k + j]) * (1.0 + std::abs(pv[i]));
        }
        S.l[j] = std::isinf(S.l[j]) ? -reach : S.l[j];
        S.u[j] = std::isinf(S.u[j]) ? reach : S.u[j];
    }
    for (const double v : S.d) {
        if (S.k == 0 && v < 0.0) {
            return false;
        }
    }
    for (std::size_t j = 0; j < S.k; ++j) {
        if (std::isnan(S.l[j]) || std::isnan(S.u[j])) {
            return false;
        }
    }
    return true;
}


// The layers --------------------------------------------------------------------------------------

/// A convolution or a gather on the center and on the columns of G as a batch of inputs.
Star aux_planned(const Layer &L, const Star &S) {
    Star R = S;
    R.n = std::size_t(L.outputs());
    const int64_t n = int64_t(S.n), k = int64_t(S.k);
    R.c = (L.rows(Tensor::like(L.b, S.c, {1, n})).squeeze(0) + L.b).data();
    R.G = k == 0
              ? std::vector<double>{}
              : L.rows(Tensor::like(L.b, S.G, {n, k}).matrix_transpose()).matrix_transpose().data();
    aux_check_finite({&R.c, &R.G});
    return R;
}

/// A linear layer: c = W c + b, G = W G.
Star aux_affine(const Layer &L, const Star &S) {
    if (L.plan) {
        return aux_planned(L, S);
    }
    const std::vector<double> W = L.dense().data(), b = L.b.data();
    Star R = S;
    R.n = b.size();
    R.c.assign(R.n, 0.0);
    R.G.assign(R.n * S.k, 0.0);
    for (std::size_t i = 0; i < R.n; ++i) {
        double acc = 0.0;
        for (std::size_t j = 0; j < S.n; ++j) {
            acc += W[i * S.n + j] * S.c[j];
            for (std::size_t q = 0; q < S.k; ++q) {
                R.G[i * S.k + q] += W[i * S.n + j] * S.G[j * S.k + q];
            }
        }
        R.c[i] = acc + b[i];
    }
    aux_check_finite({&R.c, &R.G});
    return R;
}

/// One ReLU neuron j of the star set S; the set is emptied if the constraints cannot hold.
void aux_relu(Star &S, std::size_t j, bool bound_approx) {
    const std::size_t k = S.k;
    const std::vector<double> g(S.G.begin() + std::ptrdiff_t(j * k),
                                S.G.begin() + std::ptrdiff_t((j + 1) * k));
    // the bounds of the neuron: the box of the factors, or two linear programs
    double mid = S.c[j], rad = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        mid += 0.5 * g[i] * (S.u[i] + S.l[i]);
        rad += std::abs(0.5 * g[i] * (S.u[i] - S.l[i]));
    }
    double lo = mid - rad, up = mid + rad;
    // the slope up / (up - lo) of the triangle would be 0 or NaN
    if (!std::isfinite(up - lo)) {
        CORA_FAIL(Error::out_of_float_range, "the bounds of a neuron left the float range");
    }
    if (!bound_approx) {
        std::vector<double> minus(k);
        for (std::size_t i = 0; i < k; ++i) {
            minus[i] = -g[i];
        }
        const double least = S.c[j] + aux_minimum(g, S);
        const double largest = S.c[j] - aux_minimum(minus, S);
        // an end no program proves stays the box's: the triangle needs finite ends
        lo = std::isinf(least) ? lo : least;
        up = std::isinf(largest) ? up : largest;
    }
    if (!(lo < 0.0)) {
        return;
    }
    const double cj = S.c[j];
    // the neuron zeroed in the center and the generators
    S.c[j] = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        S.G[j * k + i] = 0.0;
    }
    if (up <= 0.0) {
        return;
    }
    // a new factor y in [0, up]: y >= 0, y >= g x + c, y <= up / (up - lo) (g x + c - lo)
    const std::size_t r = S.rows();
    std::vector<double> C((r + 3) * (k + 1), 0.0);
    for (std::size_t a = 0; a < r; ++a) {
        for (std::size_t i = 0; i < k; ++i) {
            C[a * (k + 1) + i] = S.C[a * k + i];
        }
    }
    C[(r + 0) * (k + 1) + k] = -1.0;
    for (std::size_t i = 0; i < k; ++i) {
        C[(r + 1) * (k + 1) + i] = g[i];
        C[(r + 2) * (k + 1) + i] = -up / (up - lo) * g[i];
    }
    C[(r + 1) * (k + 1) + k] = -1.0;
    C[(r + 2) * (k + 1) + k] = 1.0;
    S.C = C;
    S.d.push_back(0.0);
    S.d.push_back(-cj);
    S.d.push_back(up / (up - lo) * (cj - lo));
    // the generators gain a column, the unit vector of the neuron
    std::vector<double> G(S.n * (k + 1), 0.0);
    for (std::size_t a = 0; a < S.n; ++a) {
        for (std::size_t i = 0; i < k; ++i) {
            G[a * (k + 1) + i] = S.G[a * k + i];
        }
    }
    G[j * (k + 1) + k] = 1.0;
    S.G = G;
    S.l.push_back(0.0);
    S.u.push_back(up);
    S.k = k + 1;
}


// Back to a constrained zonotope ------------------------------------------------------------------

/// The constrained zonotope of a star set; empty if the
/// constraints cannot hold.
ConZonotope aux_con_zonotope(Star S, const Tensor &like) {
    const std::size_t n = S.n, k = S.k;
    // the rows scaled by their length
    for (std::size_t a = 0; a < S.rows(); ++a) {
        double sum = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            sum += S.C[a * k + i] * S.C[a * k + i];
        }
        const double norm = std::sqrt(sum);
        for (std::size_t i = 0; i < k; ++i) {
            S.C[a * k + i] = norm * S.C[a * k + i];
        }
        S.d[a] = norm * S.d[a];
    }
    // the rows that bound one factor give its range; the others stay constraints
    std::vector<double> u = S.u, l = S.l;
    std::vector<bool> bound_u(k, false), bound_l(k, false), keep(S.rows(), true);
    for (std::size_t a = 0; a < S.rows(); ++a) {
        std::size_t col = 0;
        if (aux_unit_row(S, a, 1.0, col)) {
            u[col] = bound_u[col] ? std::min(u[col], S.d[a]) : S.d[a];
            bound_u[col] = true;
            keep[a] = false;
        } else if (aux_unit_row(S, a, -1.0, col)) {
            l[col] = bound_l[col] ? std::max(l[col], -S.d[a]) : -S.d[a];
            bound_l[col] = true;
            keep[a] = false;
        }
    }
    // a factor without a value leaves the empty set
    for (std::size_t i = 0; i < k; ++i) {
        if (l[i] > u[i]) {
            return ConZonotope::empty(int64_t(n));
        }
    }
    // the factors in the unit box: x = cen + R y
    std::vector<double> cen(k), R(k);
    for (std::size_t i = 0; i < k; ++i) {
        cen[i] = 0.5 * (l[i] + u[i]);
        R[i] = 0.5 * (u[i] - l[i]);
    }
    // the center and the generators in the unit box
    std::vector<double> c = S.c, G = S.G;
    for (std::size_t a = 0; a < n; ++a) {
        for (std::size_t i = 0; i < k; ++i) {
            c[a] += S.G[a * k + i] * cen[i];
            G[a * k + i] = S.G[a * k + i] * R[i];
        }
    }
    // each remaining row C y <= d becomes an equality with a slack factor in [-1, 1]
    std::vector<std::size_t> rows;
    for (std::size_t a = 0; a < S.rows(); ++a) {
        if (keep[a]) {
            rows.push_back(a);
        }
    }
    const std::size_t p = rows.size(), m = k + p;
    std::vector<double> A(p * m, 0.0), b(p), Gt(m * n, 0.0);
    for (std::size_t r = 0; r < p; ++r) {
        double dr = S.d[rows[r]], lr = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            dr -= S.C[rows[r] * k + i] * cen[i];
            A[r * m + i] = S.C[rows[r] * k + i] * R[i];
            lr -= std::abs(A[r * m + i]);
        }
        if (lr > dr) {
            return ConZonotope::empty(int64_t(n));
        }
        b[r] = 0.5 * (lr + dr);
        A[r * m + k + r] = 0.5 * (dr - lr);
    }
    // the generators as rows
    for (std::size_t a = 0; a < n; ++a) {
        for (std::size_t i = 0; i < k; ++i) {
            Gt[i * n + a] = G[a * k + i];
        }
    }
    const Shape gs{int64_t(m), int64_t(n)};
    if (p == 0) {
        return ConZonotope(Tensor::like(like, c, {int64_t(n)}), Tensor::like(like, Gt, gs));
    }
    return ConZonotope(Tensor::like(like, c, {int64_t(n)}), Tensor::like(like, Gt, gs),
                       Tensor::like(like, A, {int64_t(p), int64_t(m)}),
                       Tensor::like(like, b, {int64_t(p)}));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NeuralNetwork::evaluate_con_zonotope are wrong.
void aux_check_inputs(const NeuralNetwork &self, const ConZonotope &X,
                      const std::vector<Activation> &activations) {
    if (!(X.dim() == self.input_dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the set has the dimension " +
                                                 std::to_string(X.dim()) + ", the network takes " +
                                                 std::to_string(self.input_dim()));
    }
    if (const Shape s = X.tensor_shape(), in = self.input_shape();
        s.size() > 1 && in.size() > 1 && !(s == in)) {
        CORA_FAIL(Error::dimension_mismatch, "the elements of the set have the shape " +
                                                 shape_text(s) + ", the network takes " +
                                                 shape_text(in));
    }
    if (!(X.c().ndim() == 1)) {
        CORA_FAIL(Error::not_supported, std::string("a constrained zonotope takes a single set"));
    }
    if (!(self.is_chain())) {
        CORA_FAIL(Error::not_supported,
                  std::string("a constrained zonotope takes a chain of layers"));
    }
    // only the layers CORA converts
    for (const Activation a : activations) {
        if (!(a == Activation::identity || a == Activation::relu)) {
            CORA_FAIL(Error::not_supported,
                      std::string("a constrained zonotope takes identity and ReLU layers "
                                  "only (CORA's nnLayerNotSupported)"));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The evaluation ----------------------------------------------------------------------------------

ConZonotope NeuralNetwork::evaluate_con_zonotope(const ConZonotope &X,
                                                 const NnOptions &options) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, X, pairs_.activations);
    }

    // 1. the star set through the layers, each ReLU neuron by neuron
    Star S;
    // 2. an empty input has an empty image
    if (!aux_star(X, S)) {
        return ConZonotope::empty(output_dim());
    }
    // 3. the layers in turn
    for (std::size_t k = 0; k < pairs_.layers.size(); ++k) {
        S = aux_affine(pairs_.layers[k], S);
        if (pairs_.activations[k] == Activation::relu) {
            for (std::size_t j = 0; j < S.n; ++j) {
                aux_relu(S, j, options.bound_approx);
            }
        }
    }
    // 4. the image of the star set
    return with_tensor_shape(aux_con_zonotope(S, X.c()), pairs_.layers.back().shape(true));
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
