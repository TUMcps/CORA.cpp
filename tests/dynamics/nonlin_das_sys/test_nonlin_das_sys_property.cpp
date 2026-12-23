// test_nonlin_das_sys_property - the algebraic solves and the linearization of a DAE
//
// For x' = f(x, y, u), 0 = g(x, y, u) with a monotone g, on seeded random states and inputs:
// Newton's method for the algebraic variables leaves a residual of g below 1e-9 and finds the root
// that a bisection finds (the algebraic variables of the columns, the consistent initial state, the
// steady state with f = 0 and g = 0), and the linearization is the Jacobian of the reduced flow
// F(x, u) = f(x, y(x, u), u): its A and B against central finite differences, its f0 and u_const
// against F at the point, and its expansion point half a step along the flow. The values of f and
// g, their Jacobians (central differences) and the enclosures of their second derivatives over a
// box (second differences at sampled points) are those of the host formulas.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/nonlinDASys/newton_algebraic
// PROPERTY: contDynamics/@nonlinDASys/consistentInitialState.m
// PROPERTY: contDynamics/@nonlinDASys/steadyState.m
// PROPERTY: contDynamics/@nonlinDASys/private/priv_linearize.m
// PROPERTY: coracpp/nonlinDASys/derivative_evaluation
// PROPERTY: coracpp/nonlinDASys/hessian_enclosure

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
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

using Vars = std::vector<Expr>;

/// x0' = -x0 + 0.5 y0 + u, x1' = -x1 + 0.3 y1 + x0 x1 / 4; the constraints y0 + 0.3 y0^3 = x0 + 0.2
/// u (strictly monotone in y0) and y1 = 0.4 y0 + sin(x1).
NonlinDASys system() {
    return NonlinDASys(
        [](const Vars &x, const Vars &y, const Vars &u) {
            return Vars{-1 * x[0] + 0.5 * y[0] + u[0],
                        -1 * x[1] + 0.3 * y[1] + 0.25 * (x[0] * x[1])};
        },
        [](const Vars &x, const Vars &y, const Vars &u) {
            return Vars{y[0] + 0.3 * pow(y[0], 3) - x[0] - 0.2 * u[0],
                        y[1] - 0.4 * y[0] - sin(x[1])};
        },
        2, 1, 2);
}

/// The root of y + 0.3 y^3 = r by bisection, an independent reference for the first constraint.
double bisect(double r) {
    double lo = -50, hi = 50;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        (mid + 0.3 * mid * mid * mid < r ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

/// The algebraic variables by the bisection of the first constraint and the second in closed form.
std::vector<double> reference_y(double x0, double x1, double u) {
    const double y0 = bisect(x0 + 0.2 * u);
    return {y0, 0.4 * y0 + std::sin(x1)};
}

/// The reduced flow F(x, u) = f(x, y(x, u), u), the algebraic variables from the Newton solve.
std::vector<double> reduced_flow(const NonlinDASys &sys, const std::vector<double> &x, double u) {
    const Tensor y =
        sys.consistent_initial_state(test::vec(x), test::vec({0.0, 0.0}), test::vec({u}));
    return sys.dynamics(test::vec(x), y, test::vec({u})).data();
}

/// Newton from a distant guess leaves a residual below 1e-9 and finds the bisection's root (one
/// column at a time: the Jacobians of the columns are those of one point).
void newton_finds_the_root(Rng &rng) {
    const NonlinDASys sys = system();
    for (int rep = 0; rep < 8; ++rep) {
        const std::vector<double> xs = rng.uniform(2, -2.0, 2.0);
        const double us = rng.uniform(-1.0, 1.0);
        const Tensor x = test::column(xs), u = test::column({us}), y0 = Tensor::zeros({2, 1});
        for (const bool add_last : {true, false}) {
            const Tensor y = sys.newton_algebraic(x, y0, u, add_last);
            const double residual = sys.constraints_columns(x, y, u).abs().max().item();
            check(residual < 1e-9, std::string("newton: the residual of g is ") +
                                       std::to_string(residual) +
                                       (add_last ? " with the last step" : " without it"));
            const std::vector<double> got = y.data(), ref = reference_y(xs[0], xs[1], us);
            const double gap = std::max(std::abs(got[0] - ref[0]), std::abs(got[1] - ref[1]));
            check(gap < 1e-8, "newton: the root is the bisection's, off by " + std::to_string(gap));
        }
    }
}

/// Newton is for one point, as CORA's consistentInitialState: two columns are refused (their
/// Jacobians are not those of one point), not solved with the Jacobian of the first.
void newton_refuses_two_columns() {
    const NonlinDASys sys = system();
    const Tensor x = Tensor::concat({test::column({0.3, -0.2}), test::column({0.5, 0.1})}, -1);
    const Tensor y0 = Tensor::zeros({2, 2}), u = test::column({0.1});
    check(test::raises([&] { sys.newton_algebraic(x, y0, u, true); }, Error::dimension_mismatch),
          "newton: two columns are a dimension mismatch");
}

/// The consistent initial state and the steady state satisfy their equations.
void consistent_and_steady(Rng &rng) {
    const NonlinDASys sys = system();
    for (int rep = 0; rep < 6; ++rep) {
        const std::vector<double> x = rng.uniform(2, -2.0, 2.0);
        const double u = rng.uniform(-1.0, 1.0);
        const Tensor y =
            sys.consistent_initial_state(test::vec(x), test::vec({3.0, -3.0}), test::vec({u}));
        const std::vector<double> ref = reference_y(x[0], x[1], u), got = y.data();
        check(std::abs(got[0] - ref[0]) < 1e-8 && std::abs(got[1] - ref[1]) < 1e-8,
              "consistent initial state: the bisection's root");
        const auto [xs, ys] =
            sys.steady_state(test::vec({0.0, 0.0}), test::vec({0.0, 0.0}), test::vec({u}));
        const Tensor f = sys.dynamics(xs, ys, test::vec({u})),
                     g = sys.constraints(xs, ys, test::vec({u}));
        check(f.abs().max().item() < 1e-8 && g.abs().max().item() < 1e-8,
              "steady state: f = 0 and g = 0, off by " + std::to_string(f.abs().max().item()));
    }
}

/// The linearization is the Jacobian of the reduced flow, at the expansion point.
void linearization_is_the_jacobian(Rng &rng) {
    const NonlinDASys sys = system();
    const double dt = 0.1, h = 1e-6;
    for (int rep = 0; rep < 5; ++rep) {
        const std::vector<double> x0 = rng.uniform(2, -1.5, 1.5);
        const double uc = rng.uniform(-0.5, 0.5), ut = rng.uniform(-0.3, 0.3),
                     gen = rng.uniform(0.05, 0.3);
        const Zonotope U(test::vec({uc}), Tensor({{gen}}));
        const Tensor y0 = sys.consistent_initial_state(test::vec(x0), test::vec({0.0, 0.0}),
                                                       test::vec({uc + ut}));
        const DaeLinearized lin = sys.linearize(test::vec(x0), y0, U, test::vec({ut}), dt);
        const std::vector<double> xs = lin.x_star.data();
        const double us = lin.u_star.data()[0];
        check(std::abs(us - (uc + ut)) < 1e-12,
              "linearize: u* is the center plus the constant input");
        // the point is half a step along the flow from the start with the given algebraic variables
        const std::vector<double> f0 = sys.dynamics(test::vec(x0), y0, test::vec({us})).data();
        check(std::abs(xs[0] - (x0[0] + 0.5 * dt * f0[0])) < 1e-12 &&
                  std::abs(xs[1] - (x0[1] + 0.5 * dt * f0[1])) < 1e-12,
              "linearize: x* is half a step on");
        check(sys.constraints(lin.x_star, lin.y_star, lin.u_star).abs().max().item() < 1e-8,
              "linearize: y* is consistent");
        // A against the central differences of the reduced flow
        const std::vector<double> A = lin.sys.A().data();
        double worst = 0;
        for (size_t j = 0; j < 2; ++j) {
            std::vector<double> xp(xs), xm(xs);
            xp[j] += h;
            xm[j] -= h;
            const std::vector<double> fp = reduced_flow(sys, xp, us),
                                      fm = reduced_flow(sys, xm, us);
            for (size_t i = 0; i < 2; ++i) {
                worst = std::max(worst, std::abs(A[i * 2 + j] - (fp[i] - fm[i]) / (2 * h)));
            }
        }
        check(worst < 1e-5,
              "linearize: A is the Jacobian of the reduced flow, off by " + std::to_string(worst));
        // B against the difference in u: the generator of the input set is dF/du times gen
        const std::vector<double> fup = reduced_flow(sys, xs, us + h),
                                  fum = reduced_flow(sys, xs, us - h),
                                  G = lin.U.generators().data();
        double bworst = 0;
        for (size_t i = 0; i < 2; ++i) {
            bworst = std::max(bworst, std::abs(G[i] - gen * (fup[i] - fum[i]) / (2 * h)));
        }
        check(bworst < 1e-5,
              "linearize: B maps the input set by dF/du, off by " + std::to_string(bworst));
        // the constant part is F at the point (g = 0 there)
        const std::vector<double> F = reduced_flow(sys, xs, us), c = lin.u_const.data();
        check(std::abs(c[0] - F[0]) < 1e-7 && std::abs(c[1] - F[1]) < 1e-7,
              "linearize: the constant part is the reduced flow at the point");
        // the algebraic Jacobians: F_inv is the inverse of dg/dy at the point
        const Jacobians gj = sys.jacobian(lin.x_star, lin.y_star, lin.u_star).second;
        check(test::close(lin.F_inv.matmul(gj.y), Tensor::eye(2), 1e-8),
              "linearize: F^-1 dg/dy = I");
    }
}

/// f and g as host functions of z = (x0, x1, y0, y1, u).
std::vector<double> host_f(const std::vector<double> &z) {
    return {-z[0] + 0.5 * z[2] + z[4], -z[1] + 0.3 * z[3] + 0.25 * z[0] * z[1]};
}
std::vector<double> host_g(const std::vector<double> &z) {
    return {z[2] + 0.3 * z[2] * z[2] * z[2] - z[0] - 0.2 * z[4],
            z[3] - 0.4 * z[2] - std::sin(z[1])};
}

/// The values on columns, the Jacobians against differences, and the second derivatives in their
/// ranges.
void derivatives_are_those_of_the_formulas(Rng &rng) {
    const NonlinDASys sys = system();
    const double h = 1e-6, h2 = 1e-4;
    for (int rep = 0; rep < 6; ++rep) {
        const std::vector<double> z = rng.uniform(5, -1.5, 1.5);
        const Tensor x = test::column({z[0], z[1]}), y = test::column({z[2], z[3]}),
                     u = test::column({z[4]});
        const std::vector<double> f = sys.dynamics_columns(x, y, u).data(),
                                  g = sys.constraints_columns(x, y, u).data();
        const std::vector<double> hf = host_f(z), hg = host_g(z);
        check(std::abs(f[0] - hf[0]) < 1e-12 && std::abs(f[1] - hf[1]) < 1e-12 &&
                  std::abs(g[0] - hg[0]) < 1e-12 && std::abs(g[1] - hg[1]) < 1e-12,
              "the values of f and g on columns are the formulas'");
        // the Jacobian blocks against central differences
        const auto [Jf, Jg] = sys.jacobian_columns(x, y, u);
        const std::vector<double> bf[3] = {Jf.x.data(), Jf.y.data(), Jf.u.data()},
                                  bg[3] = {Jg.x.data(), Jg.y.data(), Jg.u.data()};
        const size_t start[3] = {0, 2, 4}, width[3] = {2, 2, 1};
        double worst = 0;
        for (int block = 0; block < 3; ++block) {
            for (size_t c = 0; c < width[block]; ++c) {
                std::vector<double> zp(z), zm(z);
                zp[start[block] + c] += h;
                zm[start[block] + c] -= h;
                const std::vector<double> fp = host_f(zp), fm = host_f(zm), gp = host_g(zp),
                                          gm = host_g(zm);
                for (size_t r = 0; r < 2; ++r) {
                    worst = std::max(
                        {worst,
                         std::abs(bf[block][r * width[block] + c] - (fp[r] - fm[r]) / (2 * h)),
                         std::abs(bg[block][r * width[block] + c] - (gp[r] - gm[r]) / (2 * h))});
                }
            }
        }
        check(worst < 1e-5,
              "the Jacobians are the finite differences, off by " + std::to_string(worst));
        // the second derivatives over a box around z hold the second differences at sampled points
        const Range bx(test::column({z[0] - 0.1, z[1] - 0.1}),
                       test::column({z[0] + 0.1, z[1] + 0.1})),
            by(test::column({z[2] - 0.1, z[3] - 0.1}), test::column({z[2] + 0.1, z[3] + 0.1})),
            bu(test::column({z[4] - 0.1}), test::column({z[4] + 0.1}));
        const auto [Hf, Hg] = sys.hessian_enclosure(bx, by, bu);
        check(Hf.size() == 2 * 25 && Hg.size() == 2 * 25,
              "the Hessians have n (n + p + m)^2 and p (n + p + m)^2 entries");
        bool held = true;
        for (int s = 0; s < 4; ++s) {
            const std::vector<double> q = {
                z[0] + rng.uniform(-0.1, 0.1), z[1] + rng.uniform(-0.1, 0.1),
                z[2] + rng.uniform(-0.1, 0.1), z[3] + rng.uniform(-0.1, 0.1),
                z[4] + rng.uniform(-0.1, 0.1)};
            for (size_t j = 0; j < 5; ++j) {
                for (size_t k = 0; k < 5; ++k) {
                    // d2/dz_j dz_k by the four-point difference at the shifted points
                    std::vector<double> pp(q), pm(q), mp(q), mm(q);
                    pp[j] += h2;
                    pp[k] += h2;
                    pm[j] += h2;
                    pm[k] -= h2;
                    mp[j] -= h2;
                    mp[k] += h2;
                    mm[j] -= h2;
                    mm[k] -= h2;
                    // f and g at them
                    const std::vector<double> a = host_f(pp), b = host_f(pm), c = host_f(mp),
                                              d = host_f(mm), ga = host_g(pp), gb = host_g(pm),
                                              gc = host_g(mp), gd = host_g(mm);
                    // the second differences against the ranges
                    for (size_t i = 0; i < 2; ++i) {
                        const double sf = (a[i] - b[i] - c[i] + d[i]) / (4 * h2 * h2),
                                     sg = (ga[i] - gb[i] - gc[i] + gd[i]) / (4 * h2 * h2);
                        const auto in = [&](const std::optional<Range> &r, double v) {
                            return r ? r->lo.item() - 1e-3 <= v && v <= r->hi.item() + 1e-3
                                     : std::abs(v) < 1e-3;
                        };
                        held = held && in(Hf[(i * 5 + j) * 5 + k], sf) &&
                               in(Hg[(i * 5 + j) * 5 + k], sg);
                    }
                }
            }
        }
        check(held, "the second derivatives over a box hold the second differences at its points");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(26);
    newton_finds_the_root(rng);
    newton_refuses_two_columns();
    consistent_and_steady(rng);
    linearization_is_the_jacobian(rng);
    derivatives_are_those_of_the_formulas(rng);
    return test::finish("nonlin_das_sys property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
