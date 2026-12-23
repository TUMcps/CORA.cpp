// test_dynamics_reach_lean - the algorithms of the ARCH-COMP benchmarks that need e^{A dt}
//
// The steps of "poly", of "lin" at tensor order 3 on a polynomial zonotope and of the DAE
// linearization take e^{A dt} on the lean backend as on every other, and the reach-avoid
// verification with zonotopes takes its witnesses, there as on every backend, from an exponential
// that only tunes. Properties: trajectories stay in the sets, which agree with eigen's; the
// verdicts are eigen's.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/linearSys/suggest_expm

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_suggest_expm.h"
#include "spec_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using cora::tensor::Expr;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// The bounds of a set as one vector, lower then upper.
std::vector<double> bounds(const Interval &I) {
    std::vector<double> out = I.inf().data(), hi = I.sup().data();
    out.insert(out.end(), hi.begin(), hi.end());
    return out;
}

/// Whether the two boxes differ by less than 1e-8.
bool same_box(const std::vector<double> &a, const std::vector<double> &b) {
    bool ok = a.size() == b.size() && !a.empty();
    for (std::size_t i = 0; ok && i < a.size(); ++i) {
        ok = test::close(a[i], b[i], 1e-8);
    }
    return ok;
}

/// Whether the point lies in the box [lo, hi] given as one vector.
bool holds(const std::vector<double> &box, const std::vector<double> &p) {
    bool ok = box.size() == 2 * p.size();
    for (std::size_t i = 0; ok && i < p.size(); ++i) {
        ok = p[i] >= box[i] - 1e-9 && p[i] <= box[p.size() + i] + 1e-9;
    }
    return ok;
}

/// The Van der Pol oscillator with one input.
NonlinearSys van_der_pol() {
    return NonlinearSys(
        [](const Vars &x, const Vars &u) {
            return Vars{x[1], (1 - x[0] * x[0]) * x[1] - x[0] + u[0]};
        },
        2, 1);
}

/// The interval of the last time point of a polynomial reach on the backend.
std::vector<double> poly_box(const std::string &backend, bool polynomialization) {
    const BackendScope scope(backend);
    const PolyZonotope X0(Zonotope(Tensor({1.4, 2.3}), Tensor({{0.05, 0.0}, {0.0, 0.05}})));
    const ReachProblem<PolyZonotope> problem{.initial_set = X0, .t_final = 0.1};
    const ReachSet<PolyZonotope> R =
        polynomialization
            ? van_der_pol().reach(problem, alg::Polynomialization{.time_step = 0.01,
                                                                  .taylor_terms = 4,
                                                                  .zonotope_order = 20,
                                                                  .error_order = 5,
                                                                  .intermediate_order = 10})
            : van_der_pol().reach(
                  problem, alg::PolyNonlinearReach{alg::Linearization{.time_step = 0.01,
                                                                      .taylor_terms = 4,
                                                                      .zonotope_order = 20,
                                                                      .tensor_order = 3,
                                                                      .error_order = 5,
                                                                      .intermediate_order = 10}});
    return bounds(R.time_point.back().interval());
}

/// The state at t = 0.1 from the center of the initial set (eigen's simulation).
std::vector<double> van_der_pol_end() {
    return van_der_pol()
        .simulate({.initial_state = Tensor({{1.4, 2.3}}), .input = Tensor({0.0}), .t_final = 0.1},
                  alg::RungeKutta4{.time_step = 1e-3, .max_step = 1e-3})
        .points()
        .back()
        .data();
}

/// "poly" and "lin" at tensor order 3 from a polynomial zonotope.
void polynomial_steps() {
    const std::vector<double> end = van_der_pol_end();
    for (const bool polynomialization : {true, false}) {
        const std::string name = polynomialization ? "poly" : "lin, tensor order 3";
        const std::vector<double> lean = poly_box("lean", polynomialization);
        check(same_box(lean, poly_box("eigen", polynomialization)), name + ": lean as eigen");
        check(holds(lean, end), name + ": the trajectory stays in the set");
    }
}

/// x' = y, 0 = y - x^2, the interval of the last time point on the backend.
std::vector<double> dae_box(const std::string &backend) {
    const BackendScope scope(backend);
    const NonlinDASys sys(
        [](const Vars &, const Vars &y, const Vars &) { return Vars{y[0]}; },
        [](const Vars &x, const Vars &y, const Vars &) { return Vars{y[0] - x[0] * x[0]}; }, 1, 0,
        1);
    const ReachProblem<> problem{.initial_set = Zonotope(Tensor({0.5}), Tensor({{0.01}})),
                                 .t_final = 0.1,
                                 .y0_guess = test::vec({0.25})};
    const ReachSet<> R = sys.reach(problem, alg::DaeLinearization{.time_step = 0.01});
    return bounds(R.time_point.back().interval());
}

/// The DAE linearization: x(t) = x0 / (1 - x0 t).
void dae_steps() {
    const std::vector<double> lean = dae_box("lean");
    check(same_box(lean, dae_box("eigen")), "DAE: lean as eigen");
    check(holds(lean, {0.5 / (1 - 0.05)}), "DAE: the solution stays in the set");
}

/// The zonotope verification of a damped oscillator against y2 <= bound.
VerifyResult verify(const std::string &backend, double bound) {
    const BackendScope scope(backend);
    const LinearSys sys(Tensor({{-0.1, 1.0}, {-1.0, -0.1}}), Tensor({{0.0}, {1.0}}));
    ReachProblem<> problem;
    problem.initial_set = Zonotope(Tensor({1.0, 0.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}));
    problem.input_set = Zonotope(Tensor({0.0}), Tensor({{0.0}}));
    problem.t_final = 2.0;
    const Specification spec =
        Specification::safe_set(test::halfspace(test::column({0.0, 1.0}), bound));
    return sys.verify(problem, {spec}, alg::ReachAvoidZonotope{});
}

/// The reach-avoid verification with zonotopes: one bound that holds, one that a witness breaks.
void zonotope_verification() {
    for (const double bound : {2.0, 0.05}) {
        for (const std::string backend : {"lean", "eigen"}) {
            const VerifyResult res = verify(backend, bound);
            const std::string name = backend + ", y2 <= " + std::to_string(bound);
            check(res.verified == (bound > 1.0), name + ": the verdict");
            check(res.falsification.has_value() == (bound < 1.0), name + ": the witness");
        }
    }
}

/// The suggested exponential against eigen's: rotations, stiff decay, a nilpotent matrix, zero.
void suggested_exponential() {
    Rng rng(4);
    std::vector<std::vector<double>> matrices{{-0.2, 2.0, -2.0, -0.2},
                                              {-80.0, 1.0, 0.0, -0.5},
                                              {0.0, 3.0, 0.0, 0.0},
                                              {0.0, 0.0, 0.0, 0.0}};
    for (int i = 0; i < 20; ++i) {
        matrices.push_back(rng.uniform(4, -3.0, 3.0));
    }
    for (const std::vector<double> &M : matrices) {
        const std::vector<double> E = priv_suggest_expm(M, 2);
        const std::vector<double> R = Tensor::from_data(M, {2, 2}).expm().data();
        bool ok = E.size() == R.size();
        for (std::size_t i = 0; ok && i < E.size(); ++i) {
            ok = test::close(E[i], R[i], 1e-10);
        }
        check(ok, "the suggested exponential agrees with eigen's");
    }
    const double inf = std::numeric_limits<double>::infinity();
    check(std::isnan(priv_suggest_expm({inf}, 1)[0]), "not finite: NaN");
}

/// A wrong exponential changes what is tried, never a verdict: with zeros, huge values and NaN
/// the violated bound is never verified, and the bound that holds is never falsified. Every backend
/// asks for it: only the arithmetic of the passes changes.
void a_wrong_exponential(const std::string &backend) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const double value : {0.0, 1.0, -1e3, 1e30, nan}) {
        int calls = 0;
        priv_suggest_expm_set([value, &calls](const std::vector<double> &, int64_t n) {
            ++calls;
            return std::vector<double>(std::size_t(n * n), value);
        });
        for (const double bound : {2.0, 0.05}) {
            const std::string name =
                backend + ", e^M = " + std::to_string(value) + ", y2 <= " + std::to_string(bound);
            try {
                const VerifyResult res = verify(backend, bound);
                check(bound > 1.0 ? !res.falsification.has_value() : !res.verified,
                      name + ": no wrong verdict");
            } catch (const Error &e) {
                // an error bound without a value: refused, no verdict
                check(std::string(e.what()).find("error bound") != std::string::npos,
                      name + ": refused for the error bound");
            }
        }
        check(calls > 0, backend + ": the suggestion is asked for");
    }
    priv_suggest_expm_set({});
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    polynomial_steps();
    dae_steps();
    zonotope_verification();
    suggested_exponential();
    a_wrong_exponential("lean");
    a_wrong_exponential("eigen");
    return test::finish("reach on the lean backend");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
