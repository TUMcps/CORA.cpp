// test_linear_sys_reach_constant_input - the states of a rotation under a constant input
//
// x' = [0 1; -1 0] x + (1, 0) from {0} is x(t) = (sin t, cos t - 1). The set over a step is made
// from the set over the step before mapped by e^{A dt}, so the curvature of the constant input has
// to be mapped with it: CORA adds it unmapped in every step (standard, wrapping_free) or drops it
// after the first (from_start, decomposition), and states lie outside its sets (CORALean
// LinearSys.standardRtiCora_counterexample). Property: every sampled state lies in the set of its
// step and at its end, for the four algorithms, three step sizes and every backend.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <string>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Every sampled state of [0, 6] lies in the set of its step, and each step's end in its set.
void states_inside(const ReachSet<> &R, double dt, const std::string &what) {
    const auto state = [](double t) { return Tensor({std::sin(t), std::cos(t) - 1.0}); };
    bool inside = !R.time_interval.empty();
    for (std::size_t k = 0; k < R.time_interval.size(); ++k) {
        for (int j = 0; j <= 20; ++j) {
            const double t = dt * (double(k) + double(j) / 20.0);
            inside =
                inside &&
                R.time_interval[k].interval().contains(state(t), default_tol(DType::float64)).all();
        }
        const double end = dt * double(k + 1);
        inside =
            inside &&
            R.time_point[k + 1].interval().contains(state(end), default_tol(DType::float64)).all();
    }
    check(inside, what);
}

/// The four algorithms at one step size.
void four_algorithms(double dt, const std::string &b) {
    const LinearSys sys(Tensor({{0.0, 1.0}, {-1.0, 0.0}}), Tensor({{1.0}, {0.0}}));
    ReachProblem<> p;
    p.initial_set = Zonotope(Tensor({0.0, 0.0}), Tensor::zeros({0, 2}));
    p.input_set = Zonotope(Tensor({1.0}), Tensor::zeros({0, 1}));
    p.t_final = 6.0;
    const std::string at = b + ", dt = " + std::to_string(dt);
    states_inside(sys.reach(p, alg::Standard{.time_step = dt}), dt, at + ": standard");
    states_inside(sys.reach(p, alg::WrappingFree{.time_step = dt}), dt, at + ": wrapping_free");
    states_inside(sys.reach(p, alg::FromStart{.time_step = dt}), dt, at + ": from_start");
    states_inside(sys.reach(p, alg::Decomposition{.time_step = dt, .partition = {{0, 1}}}), dt,
                  at + ": decomposition");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        for (const double dt : {1.0, 0.5, 0.125}) {
            four_algorithms(dt, b);
        }
    });
    return test::finish("linearSys reach with a constant input");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
