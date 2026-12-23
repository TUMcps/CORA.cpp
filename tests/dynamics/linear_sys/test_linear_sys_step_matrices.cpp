// test_linear_sys_step_matrices - the matrices that the steps of a system share

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// PROPERTY: coracpp/linearSys/step_matrices
// PROPERTY: coracpp/linearSys/step_matrices

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_step_matrices.h"
#include "testing.h"

#include <cmath>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Random systems: e^{A dt} times e^{-A dt} is the identity, the steps reach the horizon, and there
/// is an input solution exactly if the problem has an input set.
void the_matrices_of_the_steps() {
    Rng rng(53);
    bool good = true;
    for (int trial = 0; trial < 20; ++trial) {
        const Tensor A = Tensor::from_data(rng.uniform(9, -1.0, 1.0), {3, 3});
        const dynamics::LinearSys sys(A, Tensor::eye(3));
        dynamics::alg::Standard options;
        options.time_step = rng.uniform(0.01, 0.1);
        // with and without an input set
        dynamics::ReachProblem<sets::Zonotope> problem{
            .initial_set = sets::Zonotope(Tensor::zeros({3}), Tensor::eye(3)), .t_final = 1.0};
        if (trial % 2 == 0) {
            problem.input_set = sets::Zonotope(Tensor::zeros({3}), Tensor::eye(3) * 0.1);
        }
        const auto m = dynamics::alg::priv_step_matrices(sys, problem, options);
        const Tensor back = (A * -options.time_step).expm();
        good = good && test::close(m.e_adt.matmul(back), Tensor::eye(3), 1e-12) &&
               m.steps * options.time_step >= 1.0 - 1e-9 &&
               (m.steps - 1) * options.time_step < 1.0 && m.in.has_value() == (trial % 2 == 0);
    }
    check(good, "the matrices of the steps");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    the_matrices_of_the_steps();
    return test::finish("linear_sys step matrices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
