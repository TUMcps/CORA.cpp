// test_nonlinear_arx_general_output_model - general_output_model: MATLAB CORA, linear model
//
// The general output matrices and the nominal outputs of CORA's example equal MATLAB CORA's; with a
// linear equation the general output model is that of the linear ARX model (CORA's
// test_nonlinearARX_computeGO, random first outputs and inputs, fixed seed); wrong calls are
// refused, and the checks off do not change the model.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearARX/computeGO.m
// PROPERTY: contDynamics/@nonlinearARX/computeGO.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/arx_testing.h"
#include "cont_dynamics/linear_arx/matlab_reference_arx.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Matches matlab cora.
void matches_matlab_cora(const std::string &b) {
    namespace ref = matlab_reference_arx;
    const GeneralOutputModel G = test::arx::nonlinear().general_output_model(
        6, test::arx::nonlinear_y0(), test::arx::nonlinear_inputs());
    check(test::close(G.C, ref::F_C, 1e-12) && test::close(G.D, ref::F_D, 1e-12) &&
              test::close(*G.E, ref::F_E, 1e-12),
          b + ": the general output matrices of CORA");
    check(test::close(*G.y, ref::F_yref, 1e-12), b + ": the nominal outputs of CORA");
}

/// A linear equation is the linear model.
void linear_equation(const std::string &b) {
    Rng rng(3);
    const Tensor y0 =
        Zonotope(Tensor::zeros({4}), Tensor::eye(4)).rand_point(1, rng).reshape(Shape{2, 2});
    const Tensor u = Zonotope(Tensor::zeros({1}), Tensor::eye(1)).rand_point(10, rng);
    const GeneralOutputModel N = test::arx::linear_as_nonlinear().general_output_model(10, y0, u);
    const GeneralOutputModel L =
        test::arx::linear().general_output_model(10, y0.expand_dims(0), u.expand_dims(0));
    check(test::close(N.A, L.A, 1e-12) && test::close(N.B, L.B, 1e-12) &&
              test::close(N.C, L.C, 1e-12) && test::close(N.D, L.D, 1e-12),
          b + ": the general output model of the linear model");
    check(test::close(*N.y, *L.y, 1e-12), b + ": the nominal run");
}

/// Wrong calls are refused.
void wrong_calls_are_refused(const std::string &b) {
    const NonlinearARX sys = test::arx::nonlinear();
    check(
        test::raises([&] { sys.general_output_model(1, test::arx::nonlinear_y0(), std::nullopt); },
                     Error::wrong_value),
        b + ": fewer time points than the order");
    const Tensor on =
        sys.general_output_model(6, test::arx::nonlinear_y0(), test::arx::nonlinear_inputs()).C;
    ChecksScope off(false);
    check(
        test::close(
            sys.general_output_model(6, test::arx::nonlinear_y0(), test::arx::nonlinear_inputs()).C,
            on, 0),
        b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        matches_matlab_cora(b);
        linear_equation(b);
        wrong_calls_are_refused(b);
    });
    return test::finish("nonlinearARX computeGO");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
