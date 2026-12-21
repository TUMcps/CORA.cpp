// test_algorithm_by_name_systems - the overloads by name give the result of the struct
//
// The operations of the systems that test_algorithm_by_name leaves out: an overload `(…, "name",
// {options})` is the call with the struct of the name, so both give the same result bit for bit,
// and a name that the operation does not know is refused with Error::wrong_value.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA.cpp only: the choice of an algorithm by name replaces CORA's option structs.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "spec_testing.h"
#include "testing.h"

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
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// Whether two reachable sets are equal bit for bit, set by set.
bool aux_same(const ReachSet<> &a, const ReachSet<> &b) {
    if (a.time_interval.size() != b.time_interval.size() ||
        a.time_point.size() != b.time_point.size()) {
        return false;
    }
    for (std::size_t k = 0; k < a.time_interval.size(); ++k) {
        if (!a.time_interval[k].isequal(b.time_interval[k], 0.0)) {
            return false;
        }
    }
    for (std::size_t k = 0; k < a.time_point.size(); ++k) {
        if (!a.time_point[k].isequal(b.time_point[k], 0.0)) {
            return false;
        }
    }
    return true;
}

/// Runs of a system x' = f(x, u) sampled every dt from random states under constant random inputs.
Trajectory aux_runs(const NonlinearSys &sys, Rng &rng, int64_t M, int64_t K, double dt) {
    const Tensor x0 = Zonotope(Tensor::zeros({2}), Tensor::eye(2)).rand_point(M, rng);
    const Tensor u = Zonotope(Tensor::zeros({1}), Tensor::eye(1) * 0.5).rand_point(M, rng);
    const int sub = 20;
    const double h = dt / sub;
    std::vector<Tensor> xs{x0};
    Tensor x = x0;
    for (int64_t k = 1; k < K; ++k) {
        for (int s = 0; s < sub; ++s) {
            const Tensor k1 = sys.dynamics(x, u), k2 = sys.dynamics(x + k1 * (h / 2), u);
            const Tensor k3 = sys.dynamics(x + k2 * (h / 2), u), k4 = sys.dynamics(x + k3 * h, u);
            x = x + (k1 + k2 * 2 + k3 * 2 + k4) * (h / 6);
        }
        xs.push_back(x);
    }
    const Tensor U = u.expand_dims(1).broadcast_to(Shape{M, K - 1, 1});
    return Trajectory(U, Tensor::stack(xs, 1).expand_dims(1), std::nullopt, {}, dt);
}

/// LinParamSys.reach, the standard algorithm by name.
void lin_param_sys_reach() {
    const Zonotope A = Zonotope::matrix(Tensor({{-1.0, 2.0}, {-2.0, -1.0}}),
                                        Tensor({{0.1, 0.0}, {0.0, 0.1}}).expand_dims(0));
    const LinParamSys sys(A, Tensor({{0.0}, {1.0}}));
    const ReachProblem<> p{Zonotope(test::vec({1.0, 0.5}), Tensor({{0.05, 0.0}, {0.0, 0.05}})),
                           Zonotope(test::vec({0.0}), Tensor({{0.05}})), 0.2};
    alg::LinParamStandard a;
    a.time_step = 0.05;
    check(aux_same(sys.reach(p, a), sys.reach(p, "standard", {{"time_step", 0.05}})),
          "LinParamSys.reach by name");
    check(raises([&] { (void)sys.reach(p, "krylov"); }, Error::wrong_value),
          "LinParamSys.reach: an unknown name is refused");
}

/// LinearSys.identify and LinearSys.verify by name.
void linear_sys_identify_and_verify() {
    const LinearSys truth(Tensor({{-0.5, 1.0}, {-1.0, -0.3}}), Tensor({{0.0}, {1.0}}));
    const LinearSysDT sampled = truth.linear_sys_dt(0.01);
    Rng rng(4);
    const int64_t M = 5, K = 60;
    const Tensor x0 = Zonotope(Tensor::zeros({2}), Tensor::eye(2)).rand_point(M, rng);
    const Tensor u = Tensor::zeros({M, K, 1});
    const Trajectory run = sampled.simulate(x0, double(K - 1) * 0.01, u);
    const Trajectory T(u, run.x(), std::nullopt, run.t());
    const LinearFit typed = LinearSys::identify(T, alg::Dmd{});
    const LinearFit named = LinearSys::identify(T, "dmd");
    check(test::close(typed.sys.A(), named.sys.A(), 0.0) && test::close(typed.c, named.c, 0.0),
          "LinearSys.identify by name");
    check(raises([&] { (void)LinearSys::identify(T, "dmdd"); }, Error::wrong_value),
          "LinearSys.identify: an unknown name is refused");

    // verify: the verdict by name is that of the struct, on a halfspace above and below the reach
    const ReachProblem<> p{Zonotope(test::vec({1.0, 0.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}})),
                           Zonotope(test::vec({0.0}), Tensor({{0.0}})), 1.0};
    for (double bound : {5.0, 0.5}) {
        const std::vector<specification::Specification> specs = {
            specification::Specification::safe_set(
                test::halfspace(test::column({1.0, 0.0}), bound))};
        const VerifyResult a = truth.verify(p, specs, alg::ReachAvoidZonotope{});
        const VerifyResult b = truth.verify(p, specs, "reach_avoid_zonotope");
        check(a.verified == b.verified && a.iterations == b.iterations,
              "LinearSys.verify by name, bound " + std::to_string(bound));
        check(a.verified == (bound > 1.0), "LinearSys.verify: the verdict is that of the reach");
    }
}

/// NonlinearSys.identify by name, on data of a system in the span of the basis.
void nonlinear_sys_identify() {
    const NonlinearSys truth(
        [](const Vars &x, const Vars &u) {
            return Vars{x[1], -x[0] - 0.5 * x[1] + 0.2 * x[0] * x[0] + u[0]};
        },
        2, 1);
    Rng rng(2);
    const Trajectory T = aux_runs(truth, rng, 6, 40, 0.02);
    const IdentifyBasis quad{.kind = "quad"};
    const NonlinearSys typed = NonlinearSys::identify(T, alg::Dmd{}, quad);
    const NonlinearSys named = NonlinearSys::identify(T, "dmd", quad);
    const Tensor x = Zonotope(Tensor::zeros({2}), Tensor::eye(2)).rand_point(20, rng);
    const Tensor u = Zonotope(Tensor::zeros({1}), Tensor::eye(1)).rand_point(20, rng);
    check(test::close(typed.dynamics(x, u), named.dynamics(x, u), 0.0),
          "NonlinearSys.identify by name");
}

/// NonlinDASys.reach and .simulate by name, on x' = -x + y, 0 = y - x/2 - u.
void nonlin_das_sys_by_name() {
    const NonlinDASys sys(
        [](const Vars &x, const Vars &y, const Vars &) { return Vars{-1 * x[0] + y[0]}; },
        [](const Vars &x, const Vars &y, const Vars &u) { return Vars{y[0] - 0.5 * x[0] - u[0]}; },
        1, 1, 1);
    const ReachProblem<> p{.initial_set = Zonotope(test::vec({1.0}), Tensor({{0.1}})),
                           .input_set = Zonotope(test::vec({0.0}), Tensor({{0.1}})),
                           .t_final = 0.5,
                           .y0_guess = test::vec({0.0})};
    check(aux_same(sys.reach(p, alg::DaeLinearization{.time_step = 0.1}),
                   sys.reach(p, "dae_linearization", nullptr, {{"time_step", 0.1}})),
          "NonlinDASys.reach by name");
    const Trajectory a = sys.simulate(test::vec({1.0}), test::vec({0.0}), test::vec({0.2}), 0.5,
                                      alg::RungeKutta4{.time_step = 0.1});
    const Trajectory b = sys.simulate(test::vec({1.0}), test::vec({0.0}), test::vec({0.2}), 0.5,
                                      "runge_kutta4", {{"time_step", 0.1}});
    check(test::close(*a.x(), *b.x(), 0.0), "NonlinDASys.simulate by name");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    lin_param_sys_reach();
    linear_sys_identify_and_verify();
    nonlinear_sys_identify();
    nonlin_das_sys_by_name();
    return test::finish("algorithms by name, the systems");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
