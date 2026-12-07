// test_nonlinear_arx_simulate - nonlinearARX: the constructor and simulate, MATLAB CORA and by hand
//
// CORA's example model gives MATLAB CORA's run; the linear example written as a nonlinear model
// runs as the linear one (random first outputs and inputs, fixed seed); wrong models and calls are
// refused, and the checks off do not change a run.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearARX/nonlinearARX.m
// CORA: contDynamics/@nonlinearARX/simulate.m
// PROPERTY: contDynamics/@nonlinearARX/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/arx_testing.h"
#include "cont_dynamics/linear_arx/matlab_reference_arx.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Matches matlab cora.
void matches_matlab_cora(const std::string &b) {
    const NonlinearARX sys = test::arx::nonlinear();
    const Tensor y =
        *sys.simulate(test::arx::nonlinear_y0(), 1.25, test::arx::nonlinear_inputs()).y();
    check(test::close(y, matlab_reference_arx::F_y, 1e-12), b + ": the runs of CORA");
    check(sys.order() == 2 && sys.output_dim() == 3 && sys.input_dim() == 2 && sys.dim() == 6,
          b + ": the dimensions");
}

/// Runs as the linear model.
void runs_as_the_linear_model(const std::string &b) {
    Rng rng(3);
    const Tensor y0 =
        Zonotope(Tensor::zeros({2}), Tensor::eye(2)).rand_point(6, rng).reshape(Shape{3, 2, 2});
    const Tensor u =
        Zonotope(Tensor::zeros({1}), Tensor::eye(1)).rand_point(30, rng).reshape(Shape{3, 10, 1});
    const Tensor a = *test::arx::linear_as_nonlinear().simulate(y0, 0.9, u).y();
    check(test::close(a, *test::arx::linear().simulate(y0, 0.9, u).y(), 1e-12),
          b + ": the linear model");
}

/// Wrong calls are refused.
void wrong_calls_are_refused(const std::string &b) {
    const auto f = [](const std::vector<Expr> &y, const std::vector<Expr> &) {
        return std::vector<Expr>{y[0]};
    };
    check(test::raises([&] { NonlinearARX(f, 1, 0, 0, 0.1); }, Error::wrong_input_in_constructor),
          b + ": order 0");
    check(test::raises([&] { NonlinearARX(f, 1, 0, 1, 0.0); }, Error::wrong_input_in_constructor),
          b + ": a zero step");
    const NonlinearARX sys = test::arx::nonlinear();
    check(
        test::raises([&] { sys.simulate(Tensor::zeros({3, 3}), 1.25); }, Error::dimension_mismatch),
        b + ": three first outputs");
    const Tensor on =
        *sys.simulate(test::arx::nonlinear_y0(), 1.25, test::arx::nonlinear_inputs()).y();
    ChecksScope off(false);
    const Tensor y =
        *sys.simulate(test::arx::nonlinear_y0(), 1.25, test::arx::nonlinear_inputs()).y();
    check(test::close(y, on, 0), b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        matches_matlab_cora(b);
        runs_as_the_linear_model(b);
        wrong_calls_are_refused(b);
    });
    return test::finish("nonlinearARX simulate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
