// test_linear_sys_dt_general_output_model - general_output_model is the simulation
//
// For random initial states and inputs (fixed seed) the nominal outputs of the general output model
// are those of simulate, and C_k x0 + sum_j D_kj u(j) plus the part of the offsets gives every
// output; the powers of A are those of A; wrong arguments are refused.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearSysDT/computeGO.m
// PROPERTY: contDynamics/@linearSysDT/computeGO.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A damped rotation with an input, an offset, a disturbance and an output with feedthrough.
LinearSysDT aux_system() {
    return LinearSysDT(Tensor({{0.9, 0.2, 0.0}, {-0.2, 0.9, 0.1}, {0.0, 0.0, 0.8}}),
                       Tensor({{0.1, 0.0}, {0.0, 0.2}, {0.3, 0.1}}), test::vec({0.01, 0.0, -0.02}),
                       Tensor({{1.0, 0.0, 1.0}, {0.0, 1.0, 0.0}}), Tensor({{0.0, 0.5}, {0.2, 0.0}}),
                       test::vec({0.1, -0.1}), Tensor({{1.0}, {0.0}, {1.0}}),
                       Tensor({{1.0, 0.0}, {0.5, 1.0}}), 0.1);
}

/// The go model is the simulation.
void the_go_model_is_the_simulation(const std::string &b) {
    const LinearSysDT sys = aux_system();
    Rng rng(5);
    const Tensor x0 = Zonotope(test::vec({0, 0, 0}), Tensor::eye(3)).rand_point(4, rng);
    const Tensor u =
        Zonotope(test::vec({0, 0}), Tensor::eye(2)).rand_point(4 * 5, rng).reshape(Shape{4, 5, 2});
    const GeneralOutputModel G = sys.general_output_model(5, x0, u);
    const Trajectory T = sys.simulate(x0, 0.4, u);
    check(test::close(*G.y, T.y()->squeeze(1), 1e-12), b + ": the nominal outputs");
    // y(k) - k = C_k x0 + sum_j D_kj u(j) + the part of c
    const GeneralOutputModel H = sys.general_output_model(5);
    const Trajectory Z = sys.simulate(sys.A().zeros_like(Shape{1, 3}), 0.4);
    for (int64_t k = 0; k < 5; ++k) {
        Tensor y = H.C.slice(0, k, k + 1).squeeze(0).matmul(x0.matrix_transpose());
        // the inputs of every step j through D_kj
        for (int64_t j = 0; j < 5; ++j) {
            y = y + H.D.slice(0, k, k + 1)
                        .slice(1, j, j + 1)
                        .reshape(Shape{2, 2})
                        .matmul(u.slice(1, j, j + 1).reshape(Shape{4, 2}).matrix_transpose());
        }
        const Tensor offset = Z.y()->slice(2, k, k + 1).reshape(Shape{2, 1});
        check(test::close((y + offset).matrix_transpose(),
                          T.y()->slice(2, k, k + 1).reshape(Shape{4, 2}), 1e-12),
              b + ": C_k and D_kj at " + std::to_string(k));
    }
    check(test::close(H.A.slice(0, 1, 2).squeeze(0), sys.A().matmul(sys.A()), 1e-14),
          b + ": A_1 = A^2");
    check(test::raises([&] { sys.general_output_model(0); }, Error::wrong_value),
          b + ": no time point");
    check(test::raises([&] { sys.general_output_model(3, Tensor({{1.0}})); },
                       Error::dimension_mismatch),
          b + ": x0 of the wrong dimension");
    ChecksScope off(false);
    check(test::close(*sys.general_output_model(5, x0, u).y, *G.y, 0), b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { the_go_model_is_the_simulation(b); });
    return test::finish("linearSysDT computeGO");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
