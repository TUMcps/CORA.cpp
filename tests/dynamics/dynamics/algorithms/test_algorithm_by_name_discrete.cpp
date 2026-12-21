// test_algorithm_by_name_discrete - the overloads by name of the discrete-time and ARX operations
//
// The conformance, the identification and the reachability of the discrete-time systems and the ARX
// models, with the algorithm given by its name: the result is that of the struct bit for bit, and a
// name that the operation does not know is refused with Error::wrong_value.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA.cpp only: the choice of an algorithm by name replaces CORA's option structs.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_arx/linear_arx.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_arx/arx_testing.h"
#include "dynamics/linear_arx/matlab_reference_arx_conform.h"
#include "dynamics/linear_sys_dt/conform_testing.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

namespace ref = matlab_reference_arx_conform;

/// The suite of the reference of the ARX conformance: 3 realizations and 6 time points.
Trajectory aux_suite() {
    return Trajectory(Tensor::from_data(ref::E_u, {1, 6, 1}), std::nullopt,
                      Tensor::from_data(ref::E_y, {1, 3, 6, 2}), {}, 0.1);
}

/// The estimate of that reference: the unit box of windows and the unit input set.
ReachProblem<> aux_estimate() {
    ReachProblem<> P;
    P.initial_set = Zonotope(Tensor::zeros({4}), Tensor::eye(4));
    P.input_set = Zonotope(Tensor::zeros({1}), Tensor::ones({1, 1}));
    return P;
}

/// Whether two results of a conformance are the same sets with the same cost.
bool aux_same(const ConformResult &a, const ConformResult &b) {
    return test::close(a.cost, b.cost, 0.0) && a.feasible == b.feasible &&
           a.sets.initial_set->isequal(*b.sets.initial_set, 0.0) &&
           a.sets.input_set->isequal(*b.sets.input_set, 0.0);
}

/// Runs of an ARX model under random inputs.
Trajectory aux_runs(const LinearARX &sys, Rng &rng) {
    const int64_t M = 4, K = 30;
    const Tensor y0 =
        Zonotope(Tensor::zeros({2}), Tensor::eye(2)).rand_point(M * 2, rng).reshape(Shape{M, 2, 2});
    const Tensor u =
        Zonotope(Tensor::zeros({1}), Tensor::eye(1)).rand_point(M * K, rng).reshape(Shape{M, K, 1});
    const Tensor y = *sys.simulate(y0, double(K - 1) * sys.time_step(), u).y();
    return Trajectory(u, std::nullopt, y, {}, sys.time_step());
}

/// LinearARX.conform and .identify by name.
void linear_arx() {
    const LinearARX sys = test::arx::linear();
    check(aux_same(sys.conform(aux_suite(), aux_estimate(), alg::ConformWhite{}),
                   sys.conform(aux_suite(), aux_estimate(), "white")),
          "LinearARX.conform by name");
    check(raises([&] { (void)sys.conform(aux_suite(), aux_estimate(), "black"); },
                 Error::wrong_value),
          "LinearARX.conform: an unknown name is refused");
    Rng rng(2);
    const Trajectory T = aux_runs(sys, rng);
    const LinearARX typed = LinearARX::identify(T, alg::Dmd{}, 2);
    const LinearARX named = LinearARX::identify(T, "dmd", 2);
    check(test::close(typed.A_bar(), named.A_bar(), 0.0) &&
              test::close(typed.B_bar(), named.B_bar(), 0.0),
          "LinearARX.identify by name");
}

/// NonlinearARX.conform and .reach by name.
void nonlinear_arx() {
    const NonlinearARX lin = test::arx::linear_as_nonlinear();
    check(aux_same(lin.conform(aux_suite(), aux_estimate(), alg::ConformWhite{}),
                   lin.conform(aux_suite(), aux_estimate(), "white")),
          "NonlinearARX.conform by name");
    const NonlinearARX sys = test::arx::nonlinear();
    const ReachProblem<> problem{
        .initial_set = Zonotope(test::arx::nonlinear_y0().reshape(Shape{6}), Tensor::eye(6) * 0.05),
        .input_set = Zonotope(test::vec({0.0, 0.05}), Tensor::eye(2) * 0.02),
        .t_final = 1.25,
        .input = test::arx::nonlinear_inputs()};
    const ReachSet<> a = sys.reach(problem, alg::DiscreteLinearization{});
    const ReachSet<> b = sys.reach(problem, "linearization");
    check(a.time_point.size() == b.time_point.size() && !a.time_point.empty(),
          "NonlinearARX.reach by name: the same steps");
    for (std::size_t k = 0; k < a.time_point.size() && k < b.time_point.size(); ++k) {
        check(a.time_point[k].isequal(b.time_point[k], 0.0), "NonlinearARX.reach by name: step");
    }
    check(raises([&] { (void)sys.reach(problem, "standard"); }, Error::wrong_value),
          "NonlinearARX.reach: an unknown name is refused");
}

/// LinearSysDT.conform by name.
void discrete_systems() {
    const LinearSysDT lin = test::conform::pedestrian();
    const Trajectory suite = test::conform::pedestrian_suite();
    const ReachProblem<> estimate = test::conform::estimate(4, 4);
    check(aux_same(lin.conform(suite, estimate, alg::ConformWhite{}),
                   lin.conform(suite, estimate, "white")),
          "LinearSysDT.conform by name");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    linear_arx();
    nonlinear_arx();
    discrete_systems();
    return test::finish("algorithms by name, discrete time and ARX");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
