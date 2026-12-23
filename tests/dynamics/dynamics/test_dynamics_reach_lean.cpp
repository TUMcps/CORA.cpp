// test_dynamics_reach_lean - the algorithms of the ARCH-COMP benchmarks that need e^{A dt}
//
// On the lean backend, which has no matrix exponential, the steps of "poly", of "lin" at tensor
// order 3 on a polynomial zonotope and of the DAE linearization enclose e^{A dt}. Each raised "the
// lean backend has no expm" before. Properties: trajectories stay in the sets, which agree with
// eigen's up to the radius of the enclosure.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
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

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    polynomial_steps();
    dae_steps();
    return test::finish("reach on the lean backend");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
