// test_algorithm_by_name_nonlinear_dt - the overloads by name of NonlinearSysDT
//
// The conformance and the identification of NonlinearSysDT, with the algorithm given by its name:
// the result is that of the struct bit for bit, and a name that the operation does not know is
// refused with Error::wrong_value.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA.cpp only: the choice of an algorithm by name replaces CORA's option structs.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys_dt/conform_testing.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether two results of a conformance are the same sets with the same cost.
bool aux_same(const ConformResult &a, const ConformResult &b) {
    return test::close(a.cost, b.cost, 0.0) && a.feasible == b.feasible &&
           a.sets.initial_set->isequal(*b.sets.initial_set, 0.0) &&
           a.sets.input_set->isequal(*b.sets.input_set, 0.0);
}

/// NonlinearSysDT.conform and .identify by name.
void nonlinear_sys_dt() {
    namespace nc = test::nonlinear_conform;
    const NonlinearSysDT sys = nc::pendulum();
    check(aux_same(sys.conform(nc::suite(), nc::estimate(), alg::ConformWhite{}),
                   sys.conform(nc::suite(), nc::estimate(), "white")),
          "NonlinearSysDT.conform by name");
    check(
        raises([&] { (void)sys.conform(nc::suite(), nc::estimate(), "red"); }, Error::wrong_value),
        "NonlinearSysDT.conform: an unknown name is refused");

    // identify: data of the runs of the autonomous map x+ = 0.9 sin(x), sampled with step 0.1
    const NonlinearSysDT map(
        [](const std::vector<tensor::Expr> &x) {
            return std::vector<tensor::Expr>{0.9 * sin(x[0])};
        },
        1, 0.1);
    Rng rng(3);
    const int64_t M = 4, K = 20;
    const Tensor x0 = Zonotope(Tensor::zeros({1}), Tensor::eye(1)).rand_point(M, rng);
    const Trajectory run = map.simulate({.initial_state = x0, .t_final = double(K - 1) * 0.1});
    const Trajectory T(std::nullopt, *run.x(), std::nullopt, {}, 0.1);
    const NonlinearSysDT typed = NonlinearSysDT::identify(T, alg::Dmd{}, {.kind = "quad"});
    const NonlinearSysDT named = NonlinearSysDT::identify(T, "dmd", {.kind = "quad"});
    const Tensor x = Zonotope(Tensor::zeros({1}), Tensor::eye(1)).rand_point(10, rng);
    check(test::close(typed.next_state(x), named.next_state(x), 0.0),
          "NonlinearSysDT.identify by name");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    nonlinear_sys_dt();
    return test::finish("algorithms by name, NonlinearSysDT");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
