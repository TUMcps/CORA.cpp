// test_nonlinear_sys_linearization_error_property - the errors hold the remainder
//
// For a system f(x, u) with products, a cube and sines, on seeded random start sets and input
// sets: linearize moves the center along the flow by half a step (x* = c + f(c, u*) dt/2), its
// constant input is f(x*, u*), its A and B are the derivatives of f there by central differences
// (an independent route), and f(x* + d, u*) - f0 - A d shrinks four times when d is halved. The
// linearization error is a bound of what the linear model leaves out: for sampled points of the
// set and of the input, f(x, u) - f(x*, u*) - A (x - x*) - B (u - u*) lies in the error set and
// within the bound of the error that priv_abstrerr_lin gives at the tensor orders 2 and 3, and in
// the set of VerrorDyn that priv_abstr_err_adaptive gives at both orders and several reduction
// factors, for a region absolute around the point of the expansion. For a quadratic system the
// dynamic error of poly-adaptive holds the change that a difference d of the start set makes in
// the quadratic form: h(z + d) - h(z), with h(z) = (f(p + z) + f(p - z)) / 2 - f(p).

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: contDynamics/@nonlinearSys/linearize.m
// PROPERTY: contDynamics/@contDynamics/private/priv_abstrerr_lin.m
// PROPERTY: contDynamics/@nonlinearSys/private/priv_abstractionError_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_poly_adaptive.h"
#include "sets/poly_zonotope/poly_zonotope_testing.h" // IWYU pragma: keep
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

/// Two states and one input, with a product, a cube and sines.
NonlinearSys smooth() {
    return NonlinearSys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[0] * x[1] + sin(x[0]) + u[0] * x[1],
                                     x[0] * x[0] * x[0] - x[1] + 0.5 * u[0] * u[0]};
        },
        2, 1);
}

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

Tensor col(const std::vector<double> &v) { return Tensor::from_data(v, {int64_t(v.size())}); }

/// A zonotope of dimension n with g generators of the given scale, around the center.
Zonotope random_zonotope(Rng &rng, const std::vector<double> &center, int g, double scale) {
    const int64_t n = int64_t(center.size());
    return Zonotope(col(center),
                    Tensor::from_data(rng.uniform(size_t(g * n), -scale, scale), {g, n}));
}

/// The state-space point of a row of points.
Tensor row(const Tensor &points, int64_t j) { return points.slice(-2, j, j + 1).squeeze(-2); }

/// f(x, u) - f(xs, us) - A (x - xs) - B (u - us), the part that the linear model leaves out.
std::vector<double> remainder(const NonlinearSys &sys, const Jacobians &J, const Tensor &xs,
                              const Tensor &us, const Tensor &x, const Tensor &u) {
    const Tensor f = sys.dynamics(x, u) - sys.dynamics(xs, us);
    const Tensor lin = J.x.matmul((x - xs).expand_dims(-1)) + J.u.matmul((u - us).expand_dims(-1));
    return (f - lin.squeeze(-1)).data();
}

/// linearize: the point, the constant input, the derivatives and the order of the model.
void linearize_follows_the_flow(Rng &rng) {
    const NonlinearSys sys = smooth();
    for (int rep = 0; rep < 8; ++rep) {
        const std::vector<double> c = rng.uniform(2, -1.0, 1.0);
        const Zonotope R = random_zonotope(rng, c, 2, 0.1);
        const Zonotope U = random_zonotope(rng, rng.uniform(1, -0.5, 0.5), 2, 0.2);
        const double dt = rng.uniform(0.02, 0.2);
        const Linearized lin = sys.linearize(R, U, dt);
        // 1. x* = c + f(c, u*) dt / 2, the input u* = the center of U
        const Tensor f_c = sys.dynamics(col(c), U.center());
        check(test::close(lin.u_star, U.center().data(), 1e-12), "u* is the center of U");
        check(test::close(lin.x_star, (col(c) + f_c * (dt / 2)).data(), 1e-12),
              "x* is the center moved by half a step along the flow");
        // 2. the constant input is f(x*, u*)
        const Tensor f0 = sys.dynamics(lin.x_star, lin.u_star);
        check(test::close(lin.f0, f0.data(), 1e-12) &&
                  test::close(lin.u_const, (f0 + lin.U.center()).data(), 1e-12),
              "the constant input is f at the expansion point");
        // 3. A and B are the derivatives there, by central differences
        const double h = 1e-6;
        bool derivatives = true;
        const std::vector<double> A = lin.sys.A().data();
        const Jacobians J = sys.jacobian(lin.x_star, lin.u_star);
        for (int64_t j = 0; j < 2; ++j) {
            std::vector<double> xp = lin.x_star.data(), xm = xp;
            xp[size_t(j)] += h;
            xm[size_t(j)] -= h;
            const std::vector<double> fp = sys.dynamics(col(xp), lin.u_star).data(),
                                      fm = sys.dynamics(col(xm), lin.u_star).data();
            for (size_t i = 0; i < 2; ++i) {
                derivatives = derivatives &&
                              std::abs(A[i * 2 + size_t(j)] - (fp[i] - fm[i]) / (2 * h)) < 1e-6;
            }
        }
        // B by the central difference in the input
        std::vector<double> up = lin.u_star.data(), um = up;
        up[0] += h;
        um[0] -= h;
        const std::vector<double> gp = sys.dynamics(lin.x_star, col(up)).data(),
                                  gm = sys.dynamics(lin.x_star, col(um)).data(), B = J.u.data();
        for (size_t i = 0; i < 2; ++i) {
            derivatives = derivatives && std::abs(B[i] - (gp[i] - gm[i]) / (2 * h)) < 1e-6;
        }
        check(derivatives, "A and B are the derivatives of f at the expansion point");
        // 4. the model is of first order: halving the deviation quarters what it leaves out
        const std::vector<double> d = rng.uniform(2, 0.05, 0.1);
        auto left = [&](double scale) {
            std::vector<double> x = lin.x_star.data();
            for (size_t i = 0; i < 2; ++i) {
                x[i] += scale * d[i];
            }
            const std::vector<double> r =
                remainder(sys, J, lin.x_star, lin.u_star, col(x), lin.u_star);
            return std::max(std::abs(r[0]), std::abs(r[1]));
        };
        check(left(0.5) <= 0.35 * left(1.0) + 1e-14,
              "halving the deviation quarters the remainder");
        // 5. the input set is B (U - u*), without its center
        check(test::close(lin.U.generators(),
                          (U.generators().matmul(J.u.matrix_transpose())).data(), 1e-12),
              "the input set is B (U - u*)");
    }
}

/// The remainder of sampled points lies in the error set and the bound, at both tensor orders.
void errors_hold_the_remainder(Rng &rng) {
    for (const NonlinearSys &sys : {smooth(), quadratic()}) {
        const int64_t n = sys.dim();
        for (int rep = 0; rep < 6; ++rep) {
            const std::vector<double> c = rng.uniform(size_t(n), -0.5, 0.5);
            const Zonotope R = random_zonotope(rng, c, 3, 0.15);
            const Zonotope U = random_zonotope(rng, rng.uniform(1, -0.3, 0.3), 2, 0.15);
            const Linearized lin = sys.linearize(R, U, 0.05);
            const Jacobians J = sys.jacobian(lin.x_star, lin.u_star);
            const Zonotope U0 = U - U.center();
            // the set of the step relative to the point of the expansion
            const Zonotope relative(R.center() - lin.x_star, R.generators());
            const Zonotope window =
                relative + random_zonotope(rng, std::vector<double>(size_t(n), 0.0), 2, 0.05);
            // the error of priv_abstrerr_lin at both tensor orders
            for (const int order : {2, 3}) {
                alg::Linearization alg;
                alg.time_step = 0.05;
                alg.tensor_order = order;
                alg.error_order = 10;
                alg.intermediate_order = 10;
                // the error of the window, and the samples of the window and of the input
                const AbstractionError e = priv_abstrerr_lin(sys, window, lin, U0, alg);
                const std::vector<double> bound = e.bound.data();
                bool inside = true, within = true;
                const Tensor X = window.rand_point(30, "standard", rng);
                const Tensor Uu = U0.rand_point(30, "standard", rng);
                // the remainder of every sample is in the set and within the bound
                for (int64_t s = 0; s < 30; ++s) {
                    const Tensor r = row(X, s) + lin.x_star, u = row(Uu, s) + lin.u_star;
                    const std::vector<double> L = remainder(sys, J, lin.x_star, lin.u_star, r, u);
                    inside = inside && e.set.contains(col(L), "exact", 1e-9).all();
                    for (size_t i = 0; i < L.size(); ++i) {
                        within = within && std::abs(L[i]) <= bound[i] * (1 + 1e-9) + 1e-12;
                    }
                }
                // both the set and the bound hold every remainder
                const std::string w =
                    "order " + std::to_string(order) + ", n = " + std::to_string(n);
                check(inside, w + ": the remainder is in the error set of priv_abstrerr_lin");
                check(within, w + ": the remainder is within the bound of priv_abstrerr_lin");
            }
            // VerrorDyn: the region absolute, around the expansion point
            const Tensor xs = lin.x_star;
            const Zonotope Rmax = relative + xs;
            for (const int order : {2, 3}) {
                for (const double zeta : {1e-3, 1e-1}) {
                    const Zonotope V = priv_abstr_err_adaptive(
                        sys, order, J.x, J.u, xs.data(),
                        Rmax + random_zonotope(rng, std::vector<double>(size_t(n), 0.0), 2, 0.02),
                        U, zeta);
                    bool inside = true;
                    const Tensor X = Rmax.rand_point(30, "standard", rng);
                    const Tensor Uu = U.rand_point(30, "standard", rng);
                    for (int64_t s = 0; s < 30; ++s) {
                        const std::vector<double> L =
                            remainder(sys, J, xs, U.center(), row(X, s), row(Uu, s));
                        inside = inside && V.contains(col(L), "exact", 1e-9).all();
                    }
                    check(inside, "order " + std::to_string(order) + ", zeta " +
                                      std::to_string(zeta) +
                                      ": the remainder is in VerrorDyn of priv_abstr_err_adaptive");
                }
            }
        }
    }
}

/// h(z) = (f(p + z) + f(p - z)) / 2 - f(p), the half quadratic form of a quadratic f at p = (xs,
/// us).
std::vector<double> half_form(const NonlinearSys &sys, const std::vector<double> &xs, double us,
                              const std::vector<double> &z) {
    const size_t n = xs.size();
    std::vector<double> xp(xs), xm(xs);
    for (size_t i = 0; i < n; ++i) {
        xp[i] += z[i];
        xm[i] -= z[i];
    }
    const std::vector<double> fp = sys.dynamics(col(xp), col({us + z[n]})).data(),
                              fm = sys.dynamics(col(xm), col({us - z[n]})).data(),
                              f0 = sys.dynamics(col(xs), col({us})).data();
    std::vector<double> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = 0.5 * (fp[i] + fm[i]) - f0[i];
    }
    return out;
}

/// The dynamic error of poly-adaptive holds the change of the quadratic form by a difference.
void dynamic_error_holds_the_change(Rng &rng) {
    const NonlinearSys sys = quadratic();
    const int64_t n = 3;
    for (int rep = 0; rep < 6; ++rep) {
        const std::vector<double> xs = rng.uniform(size_t(n), -0.5, 0.5);
        const double us = rng.uniform(-0.3, 0.3);
        const Zonotope U(col({us}), Tensor::from_data(rng.uniform(1, 0.05, 0.2), {1, 1}));
        // the start set and the differences, as polynomial zonotopes over their own factors
        auto poly = [&](double scale, int h, int q) {
            // h dependent generators on two factors, q independent ones
            Exponents E;
            std::vector<int64_t> ids = {1, 2};
            for (int j = 0; j < h; ++j) {
                E.push_back({1 + j % 2, j % 3 == 2 ? 1 : 0});
            }
            return PolyZonotope(
                Tensor::from_data(rng.uniform(size_t(n), -0.02, 0.02), {n}),
                Tensor::from_data(rng.uniform(size_t(h * n), -scale, scale), {h, n}),
                Tensor::from_data(rng.uniform(size_t(q * n), -scale / 5, scale / 5), {q, n}), E,
                ids);
        };
        const PolyZonotope Rdelta = poly(0.1, 4, 1), Rdiff = poly(0.05, 3, 1);
        for (const double zeta : {1e-4, 1e-1}) {
            // the static error gives Zdelta, the dynamic one is the error under test
            const PolyStatic S = priv_precomp_stat_error_adaptive(sys, xs, U, zeta, Rdelta);
            const Zonotope Rmax(
                col(xs),
                Tensor::from_data(std::vector<double>{0.5, 0, 0, 0, 0.5, 0, 0, 0, 0.5}, {3, 3}));
            const Zonotope V =
                priv_abstr_err_poly_adaptive(sys, xs, Rmax, S.Zdelta, Rdiff, U, zeta);
            // the change of the quadratic form for sampled points and differences
            bool holds = true;
            const Tensor Zd = S.Zdelta.rand_point(40, "standard", rng);
            for (int s = 0; s < 40; ++s) {
                const std::vector<double> zd = row(Zd, s).data();
                // a point of the differences with a centered input
                const std::vector<double> beta =
                    rng.uniform(size_t(Rdiff.independent_generators().shape()[0]), -1.0, 1.0);
                std::vector<double> zf = test::point(
                    Rdiff, {{1, rng.uniform(-1.0, 1.0)}, {2, rng.uniform(-1.0, 1.0)}}, beta);
                zf.push_back(rng.uniform(-1.0, 1.0) * U.generators().item());
                std::vector<double> sum(zd);
                for (size_t i = 0; i < sum.size(); ++i) {
                    sum[i] += zf[i];
                }
                const std::vector<double> a = half_form(sys, xs, us, sum),
                                          b = half_form(sys, xs, us, zd);
                std::vector<double> change(static_cast<size_t>(n));
                for (size_t i = 0; i < size_t(n); ++i) {
                    change[i] = a[i] - b[i];
                }
                holds = holds && V.contains(col(change), "exact", 1e-9).all();
            }
            check(holds, "the dynamic error holds the change of the quadratic form (zeta " +
                             std::to_string(zeta) + ")");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    linearize_follows_the_flow(rng);
    errors_hold_the_remainder(rng);
    dynamic_error_holds_the_change(rng);
    return test::finish("nonlinear_sys linearization error property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
