// test_dynamics_falsify - falsify of discrete-time linear and of nonlinear systems
//
// Violations of unsafe and safe sets are found and confirmed by a simulation of the test (steps of
// its own); bounds that no run reaches are not falsified; for a linear system the least robustness
// is at most that of 500 random runs (fixed seed); wrong input is refused.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSysDT/falsify.m
// PROPERTY: contDynamics/@linearSysDT/falsify.m
// CORA: contDynamics/@nonlinearSys/falsify.m
// PROPERTY: contDynamics/@nonlinearSys/falsify.m
// CORA: contDynamics/@nonlinearSysDT/falsify.m
// PROPERTY: contDynamics/@nonlinearSysDT/falsify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/falsify.h"
#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/specification/specification.h"
#include "testing.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using namespace cora::tensor;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The unsafe set x_0 >= bound, x_1 free.
Specification above(double bound) {
    return Specification::unsafe_set(Interval(vec({bound, -100.0}), vec({100.0, 100.0})));
}

/// The linear system of the tests.
LinearSysDT aux_linear() {
    return {Tensor({{1.0, 0.1}, {-0.1, 0.9}}),
            Tensor({{0.0}, {0.1}}),
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            0.1};
}

/// The problem of 20 steps from a box around (1, 0), inputs in [-1, 1].
FalsifyProblem aux_problem() {
    FalsifyProblem p;
    p.initial_set = Interval(vec({0.9, -0.1}), vec({1.1, 0.1})).zonotope();
    p.input_set = Interval(vec({-1.0}), vec({1.0})).zonotope();
    p.t_final = 2.0;
    return p;
}

/// The largest first state of the run by steps of next(x, u).
template <class Next>
double aux_peak(const FalsifyResult &r, const Next &next) {
    Tensor x = r.run.x0;
    double peak = x.slice(0, 0, 1).item();
    for (int64_t k = 0; k < r.run.u.shape()[0]; ++k) {
        x = next(x, r.run.u.slice(0, k, k + 1).reshape(Shape{1}));
        peak = std::max(peak, x.slice(0, 0, 1).item());
    }
    return peak;
}


// The properties ----------------------------------------------------------------------------------

/// A violation is found and confirmed; an unreachable one is not; the optimum beats random runs.
void linear() {
    const LinearSysDT sys = aux_linear();
    const auto next = [&](const Tensor &x, const Tensor &u) {
        return (sys.A().matmul(x.reshape(Shape{2, 1})) + sys.B()->matmul(u.reshape(Shape{1, 1})))
            .reshape(Shape{2});
    };
    // the peak of 500 random runs with constant pieces
    Rng rng(3);
    double sampled = -std::numeric_limits<double>::infinity();
    const Tensor X = aux_problem().initial_set->get().center();
    for (int run = 0; run < 500; ++run) {
        Tensor x = aux_problem().initial_set->get().rand_point(1, rng).reshape(Shape{2});
        Tensor u = X.zeros_like(Shape{1});
        for (int k = 0; k < 20; ++k) {
            if (k % 4 == 0) {
                u = Tensor::like(u, rng.uniform(1, -1.0, 1.0), {1});
            }
            x = next(x, u);
            sampled = std::max(sampled, x.slice(0, 0, 1).item());
        }
    }
    const FalsifyResult hit = falsify(sys, aux_problem(), {above(sampled - 0.01)});
    check(hit.falsified && hit.robustness < 0, "linear: a bound below a sampled run is falsified");
    check(aux_peak(hit, next) >= sampled - 0.01, "linear: the run violates it");
    const FalsifyResult far = falsify(sys, aux_problem(), {above(5.0)});
    check(!far.falsified && far.robustness > 0, "linear: an unreachable bound is not falsified");
    check(5.0 - far.robustness >= sampled - 1e-9, "linear: the optimum is at least every run");
    // a safe set that the runs leave
    const Specification safe =
        Specification::safe_set(Interval(vec({-10.0, -10.0}), vec({0.95, 10.0})));
    check(falsify(sys, aux_problem(), {safe}).falsified, "linear: a safe set");
}

/// The same for a nonlinear map and a nonlinear flow.
void nonlinear() {
    const auto f = [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
        return std::vector<Expr>{x[0] + 0.1 * x[1], x[1] - 0.1 * sin(x[0]) + 0.1 * u[0]};
    };
    const NonlinearSysDT map(f, 2, 1, 0.1);
    const FalsifyResult hit = falsify(map, aux_problem(), {above(1.2)});
    const auto next = [&](const Tensor &x, const Tensor &u) { return map.next_state(x, u); };
    check(hit.falsified && aux_peak(hit, next) >= 1.2, "discrete: a violation, confirmed");
    check(!falsify(map, aux_problem(), {above(6.0)}).falsified, "discrete: unreachable");

    const NonlinearSys flow(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[1], -sin(x[0]) + u[0]};
        },
        2, 1);
    FalsifyOptions options;
    options.time_step = 0.1;
    const FalsifyResult found = falsify(flow, aux_problem(), {above(1.2)}, options);
    check(found.falsified, "continuous: a violation");
    // a finer integration of the test confirms it
    const auto fine = [&](const Tensor &x, const Tensor &u) {
        Tensor y = x;
        for (int i = 0; i < 100; ++i) {
            y = y + flow.dynamics(y, u) * 0.001;
        }
        return y;
    };
    check(aux_peak(found, fine) >= 1.19, "continuous: the run violates it");
}

/// Wrong input is refused.
void refusals() {
    const LinearSysDT sys = aux_linear();
    {
        ChecksScope off(false);
        check(!falsify(sys, aux_problem(), {above(5.0)}).falsified, "the checks off");
    }
    const auto raises = [&](const FalsifyProblem &p, const FalsifyOptions &o, Error::Id id) {
        return test::raises([&] { (void)falsify(sys, p, {above(1.0)}, o); }, id);
    };
    FalsifyOptions multi;
    multi.algorithm = "multi_opt";
    check(raises(aux_problem(), multi, Error::not_supported), "multi_opt");
    FalsifyOptions step;
    step.time_step = 0.1;
    check(raises(aux_problem(), step, Error::not_supported), "time_step of a discrete system");
    FalsifyProblem p = aux_problem();
    p.t_final = 2.05;
    check(raises(p, {}, Error::wrong_value), "a horizon that is no multiple of the step");
    p = aux_problem();
    p.initial_set = std::nullopt;
    check(raises(p, {}, Error::wrong_value), "no initial set");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    linear();
    nonlinear();
    refusals();
    return test::finish("sampled falsify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
