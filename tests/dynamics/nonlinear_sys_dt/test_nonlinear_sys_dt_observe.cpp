// test_nonlinear_sys_dt_observe - nonlinearSysDT observe: every estimate encloses the true state
//
// Random runs (fixed seeds) of a nonlinear system with input, disturbance, noise, a linear output
// with offset and feedthrough: every observer, at both tensor orders, encloses the state of the run
// at every step. For a linear f the estimates are those of LinearSysDT::observe, up to rounding.
// Another observer and a nonlinear output equation are refused.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/observe.m
// PROPERTY: contDynamics/@contDynamics/observe.m
// CORA: contDynamics/@nonlinearSysDT/executeObserver.m
// PROPERTY: contDynamics/@nonlinearSysDT/executeObserver.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_observe_FRadA.m
// PROPERTY: contDynamics/@nonlinearSysDT/private/priv_observe_FRadA.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_observe_FRadB.m
// PROPERTY: contDynamics/@nonlinearSysDT/private/priv_observe_FRadB.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_observe_FRadC.m
// PROPERTY: contDynamics/@nonlinearSysDT/private/priv_observe_FRadC.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_observe_volMinA.m
// PROPERTY: contDynamics/@nonlinearSysDT/private/priv_observe_volMinA.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_observe_volMinB.m
// PROPERTY: contDynamics/@nonlinearSysDT/private/priv_observe_volMinB.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_observe_intersectionFreeAdaptive.m
// PROPERTY: contDynamics/@nonlinearSysDT/private/priv_observe_intersectionFreeAdaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/algorithms/f_rad_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/f_rad_b.h"
#include "cora/dynamics/linear_sys_dt/algorithms/f_rad_c.h"
#include "cora/dynamics/linear_sys_dt/algorithms/linear_observe.h"
#include "cora/dynamics/linear_sys_dt/algorithms/nom_g.h"
#include "cora/dynamics/linear_sys_dt/algorithms/observe_problem.h"
#include "cora/dynamics/linear_sys_dt/algorithms/vol_min_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/vol_min_b.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x+ = f(x, u) of two states; y = x_0 - x_1 / 2 + u / 10 + 1 / 5.
NonlinearSysDT aux_system(double nonlinear) {
    const auto f = [nonlinear](const std::vector<Expr> &x, const std::vector<Expr> &u) {
        return std::vector<Expr>{0.9 * x[0] + 0.2 * x[1] + nonlinear * sin(x[1]) + 0.1 * u[0],
                                 -0.1 * x[0] + 0.8 * x[1] + nonlinear * x[0] * x[0]};
    };
    const auto g = [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
        return std::vector<Expr>{x[0] - 0.5 * x[1] + 0.1 * u[0] + 0.2};
    };
    return {f, 2, 1, 0.1, g, 1};
}

/// The sets of the runs.
struct Bounds {
    Zonotope X0{Tensor::from_data({0.5, -0.3}, {2}),
                Tensor::from_data({0.2, 0.0, 0.05, 0.1}, {2, 2})};
    Zonotope W{Tensor::from_data({0.0, 0.0}, {2}),
               Tensor::from_data({0.01, 0.0, 0.0, 0.01}, {2, 2})};
    Zonotope V{Tensor::from_data({0.01}, {1}), Tensor::from_data({0.02}, {1, 1})};
};

/// One run of 10 steps: the states, the measurements and the inputs.
struct Run {
    std::vector<Tensor> x;
    Tensor y, u;
};

Run aux_run(const NonlinearSysDT &sys, const Bounds &b, Rng &rng) {
    const int64_t K = 10;
    Run run;
    run.u = Zonotope(Tensor::from_data({0.0}, {1}), Tensor::from_data({1.0}, {1, 1}))
                .rand_point(K, rng);
    std::vector<double> y;
    Tensor x = b.X0.rand_point(1, rng).reshape(Shape{2});
    for (int64_t k = 0; k < K; ++k) {
        const Tensor u = run.u.slice(0, k, k + 1).reshape(Shape{1});
        run.x.push_back(x);
        y.push_back(sys.output(x, u).item() + b.V.rand_point(1, rng).item());
        x = sys.next_state(x, u) + b.W.rand_point(1, rng).reshape(Shape{2});
    }
    run.y = Tensor::from_data(y, {K, 1});
    return run;
}

/// The observers of a nonlinear system; VolMin-A at a small order (it enumerates subsets).
std::vector<std::pair<std::string, alg::LinearObserve>> aux_observers() {
    return {{"frad_a", alg::FRadA{}},
            {"frad_b", alg::FRadB{}},
            {"frad_c", alg::FRadC{}},
            {"vol_min_a", alg::VolMinA{.zonotope_order = 2}},
            {"vol_min_b", alg::VolMinB{}}};
}


// The properties ----------------------------------------------------------------------------------

/// Every observer at both tensor orders encloses the states of random runs at every step.
void estimates_enclose_the_state() {
    const NonlinearSysDT sys = aux_system(0.05);
    const Bounds b;
    Rng rng(5);
    for (int trial = 0; trial < 3; ++trial) {
        const Run run = aux_run(sys, b, rng);
        const ObserveProblem problem{b.X0, b.W, b.V, run.y, run.u};
        for (const auto &[name, alg] : aux_observers()) {
            for (int order : {2, 3}) {
                const ReachSet<Set> R = sys.observe(problem, alg, {.tensor_order = order});
                bool inside = R.time_point.size() == run.x.size() && R.algorithm == name;
                for (std::size_t k = 0; inside && k < run.x.size(); ++k) {
                    inside = R.time_point[k]->contains(run.x[k], "exact", 1e-8).all();
                }
                check(inside, name + " encloses every state");
            }
        }
    }
}

/// For a linear f the boxes of the estimates are those of the linear system.
void linear_dynamics_give_the_linear_estimates() {
    const NonlinearSysDT sys = aux_system(0.0);
    const LinearSysDT linear(
        Tensor::from_data({0.9, 0.2, -0.1, 0.8}, {2, 2}), Tensor::from_data({0.1, 0.0}, {2, 1}),
        std::nullopt, Tensor::from_data({1.0, -0.5}, {1, 2}), Tensor::from_data({0.1}, {1, 1}),
        Tensor::from_data({0.2}, {1}), std::nullopt, std::nullopt, 0.1);
    const Bounds b;
    Rng rng(8);
    const Run run = aux_run(sys, b, rng);
    const ObserveProblem problem{b.X0, b.W, b.V, run.y, run.u};
    for (const auto &[name, alg] : aux_observers()) {
        // VolMin-A reduces before W is added here, so its cut by volumes picks other sets
        if (name == "vol_min_a") {
            continue;
        }
        const ReachSet<Set> R = sys.observe(problem, alg), L = linear.observe(problem, alg);
        const Interval a = R.time_point.back()->interval(), e = L.time_point.back()->interval();
        check(test::close(a.inf(), e.inf(), 1e-9) && test::close(a.sup(), e.sup(), 1e-9),
              name + " of a linear f: the linear estimate");
    }
}

/// Another observer and a nonlinear output equation are refused.
void refusals() {
    {
        ChecksScope off(false);
        Rng seeded(2);
        const Bounds bounds;
        const Run r = aux_run(aux_system(0.05), bounds, seeded);
        const ObserveProblem valid{bounds.X0, bounds.W, bounds.V, r.y, r.u};
        check(aux_system(0.05).observe(valid).time_point.size() == 10, "the checks off");
    }
    const NonlinearSysDT sys = aux_system(0.05);
    const Bounds b;
    Rng rng(2);
    const Run run = aux_run(sys, b, rng);
    const ObserveProblem problem{b.X0, b.W, b.V, run.y, run.u};
    // the observers with a gain are those of linear systems; g must be linear
    check(test::raises([&] { (void)sys.observe(problem, alg::NomG{}); }, Error::not_supported,
                       "nom_g"),
          "an observer a nonlinear system does not have");
    const auto f = [](const std::vector<Expr> &x, const std::vector<Expr> &) { return x; };
    const auto g = [](const std::vector<Expr> &x, const std::vector<Expr> &) {
        return std::vector<Expr>{x[0] * x[0]};
    };
    const NonlinearSysDT curved(f, 2, 1, 0.1, g, 1);
    check(test::raises([&] { (void)curved.observe(problem); }, Error::not_supported),
          "a nonlinear output equation");
    check(test::raises([&] { (void)sys.observe(ObserveProblem{}); }, Error::wrong_value),
          "no initial set");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    estimates_enclose_the_state();
    linear_dynamics_give_the_linear_estimates();
    refusals();
    return test::finish("nonlinearSysDT observe");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
