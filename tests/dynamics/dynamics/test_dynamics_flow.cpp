// test_dynamics_flow - ContDynamics::flow: the state after a time under a constant input
//
// A linear system is exact (the matrix exponential, with the offset of a location), a nonlinear one
// takes one Runge-Kutta step of its vector field; a system of uncertain parameters refuses.

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's simulate of a location calls ode45 instead

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void a_linear_system_is_exact(const std::string &b) {
    // x' = -x + u + c from 1 under u = 0.5 and c = 0.25: x(t) = 0.75 + 0.25 e^{-t}
    const LinearSys lin(Tensor({{-1.0}}), Tensor({{1.0}}));
    const ContDynamics &sys = lin;
    const LinearSys with_c(Tensor({{-1.0}}), Tensor({{1.0}}), test::vec({0.25}), std::nullopt);
    const double tau = 0.3;
    check(test::close(with_c.flow(test::vec({1.0}), test::vec({0.5}), tau),
                      {0.75 + 0.25 * std::exp(-tau)}, 1e-12),
          b + ": with an offset");
    check(test::close(sys.flow(test::vec({1.0}), test::vec({0.5}), tau),
                      {0.5 + 0.5 * std::exp(-tau)}, 1e-12),
          b + ": without one");
    check(test::raises([&] { return sys.flow(test::vec({1.0, 2.0}), test::vec({0.5}), tau); },
                       Error::dimension_mismatch),
          b + ": a state of another dimension");
}

void a_nonlinear_system_takes_a_runge_kutta_step(const std::string &b) {
    // x' = -x: one step of the classical method is x (1 - tau + tau^2/2 - tau^3/6 + tau^4/24)
    const NonlinearSys non([](const std::vector<Expr> &x) { return std::vector<Expr>{-x[0]}; }, 1);
    const double tau = 0.1;
    const double step = 1 - tau + tau * tau / 2 - tau * tau * tau / 6 + tau * tau * tau * tau / 24;
    check(test::close(
              static_cast<const ContDynamics &>(non).flow(test::vec({2.0}), std::nullopt, tau),
              {2.0 * step}, 1e-14),
          b + ": the classical step");
}

/// The same state with the checks off.
void the_same_with_the_checks_off(const std::string &b) {
    const LinearSys lin(Tensor({{-1.0}}), Tensor({{1.0}}));
    const Tensor on = lin.flow(test::vec({1.0}), test::vec({0.5}), 0.3);
    ChecksScope off(false);
    check(test::close(lin.flow(test::vec({1.0}), test::vec({0.5}), 0.3), on, 0),
          b + ": the same with the checks off");
}

void a_system_of_uncertain_parameters_refuses(const std::string &b) {
    const LinParamSys param(
        sets::Zonotope::matrix(Tensor({{-1.0}}), Tensor({{0.1}}).expand_dims(0)));
    check(test::raises([&] { return param.flow(test::vec({1.0}), std::nullopt, 0.1); },
                       Error::not_supported, "no single flow"),
          b + ": no single flow");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        a_linear_system_is_exact(b);
        a_nonlinear_system_takes_a_runge_kutta_step(b);
        the_same_with_the_checks_off(b);
        a_system_of_uncertain_parameters_refuses(b);
    });
    return test::finish("dynamics flow");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
