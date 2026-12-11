// test_linear_sys_flow - flow of a linear system: the exact state after a time
//
// The rotation x' = [0 1; -1 0] x turns a point by the angle tau, with and without a constant
// input.

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the steps behind CORA's simulate of a location (ode45 there)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void the_rotation_and_a_constant_input(const std::string &b) {
    const Tensor A({{0.0, 1.0}, {-1.0, 0.0}});
    const double tau = 0.7;
    // x(t) = (cos t x0 + sin t x1, -sin t x0 + cos t x1)
    const LinearSys autonomous(A);
    check(test::close(autonomous.flow(test::vec({1.0, 0.0}), std::nullopt, tau),
                      {std::cos(tau), -std::sin(tau)}, 1e-12),
          b + ": the rotation");
    // a constant input of 1 on x1' moves the center of the rotation to (1, 0)
    const LinearSys driven(A, Tensor({{0.0}, {1.0}}));
    check(test::close(driven.flow(test::vec({2.0, 0.0}), test::vec({1.0}), tau),
                      {1.0 + std::cos(tau), -std::sin(tau)}, 1e-12),
          b + ": a constant input");
    // a state of another dimension is refused, and with the checks off the state stays
    check(test::raises([&] { return driven.flow(test::vec({1.0}), test::vec({1.0}), tau); },
                       Error::dimension_mismatch),
          b + ": a state of another dimension");
    ChecksScope off(false);
    check(test::close(driven.flow(test::vec({2.0, 0.0}), test::vec({1.0}), tau),
                      {1.0 + std::cos(tau), -std::sin(tau)}, 1e-12),
          b + ": the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { the_rotation_and_a_constant_input(b); });
    return test::finish("linear_sys flow");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
