// test_linear_arx_simulate - linearARX: the constructor and simulate, MATLAB CORA and by hand
//
// CORA's example model run from two given outputs under fixed inputs gives MATLAB CORA's outputs;
// a run equals the recursion written out; runs of a batch are those of single runs; one input
// per step is taken when B_0 = 0 (CORA); wrong models and calls are refused; the checks off do
// not change a run. A single run equals its run in a batch bit for bit on Eigen. Torch does not
// promise equal bits across batch sizes: MKL and cuBLAS take another kernel for one row (a
// matrix-vector product) than for three, which sums the products of a step in another order, a
// few ulps of each output; over the six steps 64 eps bounds it.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearARX/linearARX.m
// CORA: contDynamics/@linearARX/simulate.m
// PROPERTY: contDynamics/@linearARX/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/arx_testing.h"
#include "cont_dynamics/linear_arx/matlab_reference_arx.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
#include <limits>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Matches matlab cora.
void matches_matlab_cora(const std::string &b) {
    const LinearARX sys = test::arx::linear();
    const Trajectory T =
        sys.simulate(Tensor({{1.0, 2.0}, {-1.0, 0.5}}), 0.9, test::arx::linear_inputs());
    check(test::close(*T.y(), matlab_reference_arx::C_y, 1e-12), b + ": the outputs of CORA");
    check(sys.order() == 2 && sys.output_dim() == 2 && sys.input_dim() == 1 && sys.dim() == 4,
          b + ": the dimensions");
}

/// Equals the recursion and the batch.
void equals_the_recursion(const std::string &b) {
    const LinearARX sys = test::arx::linear();
    Rng rng(3);
    const Tensor y0 =
        Zonotope(Tensor::zeros({2}), Tensor::eye(2)).rand_point(3 * 2, rng).reshape(Shape{3, 2, 2});
    const Tensor u =
        Zonotope(Tensor::zeros({1}), Tensor::eye(1)).rand_point(3 * 8, rng).reshape(Shape{3, 8, 1});
    const Tensor y = sys.simulate(y0, 0.7, u).y()->squeeze(1); // (3, 8, 2)
    // y(k) = A_1 y(k-1) + A_2 y(k-2) + B_0 u(k) + B_1 u(k-1) + B_2 u(k-2) for k = 5
    const auto at = [](const Tensor &s, int64_t k) { return s.slice(1, k, k + 1).squeeze(1); };
    const auto mat = [](const Tensor &M, int64_t i) {
        return M.slice(0, i, i + 1).squeeze(0).matrix_transpose();
    };
    const Tensor expected =
        at(y, 4).matmul(mat(sys.A_bar(), 0)) + at(y, 3).matmul(mat(sys.A_bar(), 1)) +
        at(u, 5).matmul(mat(sys.B_bar(), 0)) + at(u, 4).matmul(mat(sys.B_bar(), 1)) +
        at(u, 3).matmul(mat(sys.B_bar(), 2));
    check(test::close(at(y, 5), expected, 1e-12), b + ": the recursion");
    const Tensor single =
        sys.simulate(y0.slice(0, 1, 2).squeeze(0), 0.7, u.slice(0, 1, 2).squeeze(0))
            .y()
            ->squeeze(1);
    // bit for bit on Eigen; on torch up to 64 eps (see the docstring)
    const bool torch = b.rfind("torch", 0) == 0;
    const double ulps = torch ? 64 * std::numeric_limits<double>::epsilon() : 0.0;
    check(test::close(single.squeeze(0), y.slice(0, 1, 2).squeeze(0), ulps),
          b + ": batch = single");
    // B_0 = 0: one input per step
    const Tensor steps = sys.simulate(y0, 0.7, u.slice(1, 0, 7)).y()->squeeze(1);
    check(test::close(steps, y, 0), b + ": one input per step without feedthrough");
}

/// Wrong calls are refused.
void wrong_calls_are_refused(const std::string &b) {
    const Tensor A = Tensor::zeros({2, 2, 2}), B = Tensor::zeros({3, 2, 1});
    check(test::raises([&] { LinearARX(Tensor::zeros({2, 2, 3}), B, 0.1); },
                       Error::wrong_input_in_constructor),
          b + ": A_bar not square");
    check(test::raises([&] { LinearARX(A, Tensor::zeros({2, 2, 1}), 0.1); },
                       Error::wrong_input_in_constructor),
          b + ": B_bar of the wrong lags");
    check(test::raises([&] { LinearARX(A, B, -0.1); }, Error::wrong_input_in_constructor),
          b + ": a negative step");
    // the first outputs and the horizon of a run
    const LinearARX sys = test::arx::linear();
    check(
        test::raises([&] { sys.simulate(Tensor::zeros({3, 2}), 0.9); }, Error::dimension_mismatch),
        b + ": three first outputs");
    check(test::raises([&] { sys.simulate(Tensor::zeros({2, 2}), 0.95); }, Error::wrong_value),
          b + ": not a multiple of dt");
    // the same run with the checks off
    const Tensor on = *sys.simulate(Tensor::ones({2, 2}), 0.9, test::arx::linear_inputs()).y();
    ChecksScope off(false);
    check(test::close(*sys.simulate(Tensor::ones({2, 2}), 0.9, test::arx::linear_inputs()).y(), on,
                      0),
          b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        matches_matlab_cora(b);
        equals_the_recursion(b);
        wrong_calls_are_refused(b);
    });
    return test::finish("linearARX simulate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
