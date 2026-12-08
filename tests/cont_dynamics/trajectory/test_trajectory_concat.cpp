// test_trajectory_concat - concat of trajectories: padding with NaN
//
// Two test cases of three and two time points become one object, the shorter one padded with NaN,
// as CORA pads its arrays of trajectory objects; no parts are refused.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's arrays of trajectory objects are one batched object here

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Concat pads with nan.
void concat_pads_with_nan(const std::string &b) {
    const Trajectory A(std::nullopt, Tensor({{0.0}, {1.0}, {2.0}}), std::nullopt, {}, 0.1);
    const Trajectory B(std::nullopt, Tensor({{5.0}, {6.0}}), std::nullopt, {}, 0.1);
    const Trajectory S = Trajectory::concat({A, B});
    check(S.num_trajectories() == 2 && S.num_steps() == 3, b + ": the counts of concat");
    const std::vector<double> x = S.x()->data();
    check(x[3] == 5 && x[4] == 6 && std::isnan(x[5]), b + ": the shorter one padded with NaN");
    check(test::raises([&] { Trajectory::concat({}); }, Error::wrong_value), b + ": no parts");
    // the same with the checks off
    ChecksScope off(false);
    check(Trajectory::concat({A, B}).num_steps() == 3, b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { concat_pads_with_nan(b); });
    return test::finish("trajectory concat");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
