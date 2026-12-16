// test_poly_static_error_property - the static error of "poly-adaptive" holds the quadratic terms
//
// For a system with quadratic dynamics f in the states and the inputs (its third derivatives
// vanish), the static error Vstat of a step is the half quadratic form of the Hessian at the
// expansion point (xs, the center of U) over the start set Rdelta and the centered input set. On
// seeded random polynomial zonotopes and input sets, with a reduction factor of 1e-4 and 1e-1, the
// terms 1/2 z' H_i z of sampled points z = (r, du) of the start set and the inputs lie in the box
// of Vstat for every state i; the value is the independent reference (f(p + z) + f(p - z)) / 2 -
// f(p) of the system itself, exact for a quadratic. The zonotope Zdelta of the step holds the
// sampled points z too.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: contDynamics/@nonlinearSys/private/priv_precompStatError_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_poly_adaptive.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Three states and one input, quadratic in both.
NonlinearSys quadratic() {
    return NonlinearSys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{-x[0] + 0.5 * x[1] * x[2] + 0.3 * u[0] * x[0],
                                     -x[1] + 0.3 * x[0] * x[0] - x[2] + 0.2 * u[0] * u[0],
                                     x[1] - 0.8 * x[2] - 0.2 * x[0] * x[1] + 0.1 * x[2] * u[0]};
        },
        3, 1);
}

/// A random polynomial zonotope in n dimensions: h dependent generators over p factors with
/// exponents up to 2, and q independent generators; centered around a small point.
PolyZonotope random_poly(Rng &rng, int64_t n, int h, int p, int q, double scale) {
    Exponents E;
    for (int j = 0; j < h; ++j) {
        std::vector<int> e(static_cast<size_t>(p), 0);
        e[size_t(j % p)] = 1 + int(rng.uniform(0.0, 2.0));
        if (j % 3 == 2) {
            e[size_t((j + 1) % p)] = 1;
        }
        E.push_back(e);
    }
    std::vector<int64_t> ids(static_cast<size_t>(p));
    for (int k = 0; k < p; ++k) {
        ids[size_t(k)] = k + 1;
    }
    return PolyZonotope(
        Tensor::from_data(rng.uniform(size_t(n), -0.05, 0.05), {n}),
        Tensor::from_data(rng.uniform(size_t(h * n), -scale, scale), {h, n}),
        Tensor::from_data(rng.uniform(size_t(q * n), -scale / 5, scale / 5), {q, n}), E, ids);
}

/// A point of the set for the factors alpha and beta of the generators.
std::vector<double> point_of(const PolyZonotope &Z, const std::vector<double> &alpha,
                             const std::vector<double> &beta) {
    const int64_t n = Z.center().shape()[0];
    // the center, then the monomials of the dependent generators, then the independent ones
    std::vector<double> x = Z.center().data();
    const std::vector<double> G = Z.generators().data(), GI = Z.independent_generators().data();
    const Exponents &E = Z.exponents();
    for (size_t j = 0; j < E.size(); ++j) {
        double mono = 1.0;
        for (size_t k = 0; k < E[j].size(); ++k) {
            mono *= std::pow(alpha[k], E[j][k]);
        }
        for (int64_t i = 0; i < n; ++i) {
            x[size_t(i)] += mono * G[j * size_t(n) + size_t(i)];
        }
    }
    // the independent generators
    for (size_t j = 0; j < beta.size(); ++j) {
        for (int64_t i = 0; i < n; ++i) {
            x[size_t(i)] += beta[j] * GI[j * size_t(n) + size_t(i)];
        }
    }
    return x;
}

void static_error_holds_the_quadratic_terms() {
    const NonlinearSys sys = quadratic();
    Rng rng(91);
    const int64_t n = 3;
    for (int rep = 0; rep < 8; ++rep) {
        const PolyZonotope Rdelta = random_poly(rng, n, 4 + rep % 3, 3, 1 + rep % 2, 0.1);
        const Tensor uc = Tensor::from_data(rng.uniform(1, -0.5, 0.5), {1});
        const Zonotope U(uc, Tensor::from_data(rng.uniform(1, 0.05, 0.2), {1, 1}));
        const std::vector<double> xs = rng.uniform(size_t(n), -0.5, 0.5);
        for (const double zeta : {1e-4, 1e-1}) {
            const PolyStatic S = priv_precomp_stat_error_adaptive(sys, xs, U, zeta, Rdelta);
            const Interval box = S.Vstat.interval();
            const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
            bool holds = true, zonotope_holds = true;
            double worst = 0;
            // sampled points of the start set and of the centered inputs
            for (int s = 0; s < 60; ++s) {
                const std::vector<double> alpha = rng.uniform(3, -1.0, 1.0),
                                          beta = rng.uniform(
                                              size_t(Rdelta.independent_generators().shape()[0]),
                                              -1.0, 1.0);
                const std::vector<double> r = point_of(Rdelta, alpha, beta);
                const double gamma = rng.uniform(-1.0, 1.0);
                const double du = gamma * U.generators().item();
                // f(p + z) + f(p - z) over two, less f(p): the half quadratic form
                std::vector<double> plus(static_cast<size_t>(n)), minus(static_cast<size_t>(n));
                // the points p + z and p - z of the expansion point p = (xs, uc)
                for (int64_t i = 0; i < n; ++i) {
                    plus[size_t(i)] = xs[size_t(i)] + r[size_t(i)];
                    minus[size_t(i)] = xs[size_t(i)] - r[size_t(i)];
                }
                const double u0 = uc.item();
                const std::vector<double> fp = sys.dynamics(Tensor::from_data(plus, {n}),
                                                            Tensor::from_data({u0 + du}, {1}))
                                                   .data(),
                                          fm = sys.dynamics(Tensor::from_data(minus, {n}),
                                                            Tensor::from_data({u0 - du}, {1}))
                                                   .data(),
                                          f0 = sys.dynamics(Tensor::from_data(xs, {n}), uc).data();
                // the half quadratic form of every state against the box of Vstat
                for (int64_t i = 0; i < n; ++i) {
                    const double q = 0.5 * (fp[size_t(i)] + fm[size_t(i)]) - f0[size_t(i)];
                    worst = std::max(worst, std::max(lo[size_t(i)] - q, q - hi[size_t(i)]));
                    holds = holds && q >= lo[size_t(i)] - 1e-9 && q <= hi[size_t(i)] + 1e-9;
                }
                std::vector<double> z = r;
                z.push_back(du);
                zonotope_holds =
                    zonotope_holds &&
                    S.Zdelta.contains(Tensor::from_data(z, {n + 1}), "exact", 1e-9).all();
            }
            check(holds, "static error: a quadratic term left the box of Vstat by " +
                             std::to_string(worst) + " (zeta " + std::to_string(zeta) + ")");
            check(zonotope_holds, "static error: Zdelta holds the points of the start set");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    static_error_holds_the_quadratic_terms();
    return test::finish("poly static error property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
