// test_linear_sys_dynamics - dynamics of a linear system: A x + B u at points
//
// An autonomous system takes no input, a system with B takes one input per point or one for all.

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the vector field behind the flow of a linear system, which CORA has no method for

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void an_autonomous_system_and_one_with_inputs(const std::string &b) {
    const Tensor A({{0.0, 1.0}, {-1.0, 0.0}});
    const LinearSys autonomous(A);
    check(test::close(autonomous.dynamics(test::vec({1.0, 2.0})), {2.0, -1.0}),
          b + ": an autonomous system");
    check(test::close(autonomous.dynamics(Tensor({{1.0, 2.0}, {3.0, 4.0}})),
                      Tensor({{2.0, -1.0}, {4.0, -3.0}})),
          b + ": rows of points");
    const LinearSys driven(A, Tensor({{0.0}, {1.0}}));
    check(test::close(driven.dynamics(test::vec({1.0, 2.0}), test::vec({3.0})), {2.0, 2.0}),
          b + ": one point with an input");
    check(test::close(driven.dynamics(Tensor({{1.0, 2.0}, {3.0, 4.0}}), Tensor({{3.0}, {5.0}})),
                      Tensor({{2.0, 2.0}, {4.0, 2.0}})),
          b + ": one input per point");
    // a point of another dimension is refused, and with the checks off the values stay
    check(test::raises([&] { return driven.dynamics(test::vec({1.0}), test::vec({3.0})); },
                       Error::dimension_mismatch),
          b + ": a point of another dimension");
    ChecksScope off(false);
    check(test::close(driven.dynamics(test::vec({1.0, 2.0}), test::vec({3.0})), {2.0, 2.0}),
          b + ": the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(
        [](const std::string &b) { an_autonomous_system_and_one_with_inputs(b); });
    return test::finish("linear_sys dynamics");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
