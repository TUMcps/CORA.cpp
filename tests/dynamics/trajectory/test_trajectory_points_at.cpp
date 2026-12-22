// test_trajectory_points_at - the points of a Trajectory at one time point, and at all of them
//
// points_at gives the states (or the outputs) of every trajectory at a time point, points all of
// them; a time point outside the run and outputs that are not there are described.

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of Trajectory, split from trajectory.cpp
// CORA.cpp: coracpp/global/trajectory_data

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The states and the outputs at one time point, and at every one.
void points_at_and_points(const std::string &b) {
    const Tensor x = Tensor::from_data({0, 1, 2, 3, 4, 5, 6, 7}, {2, 1, 2, 2}); // (M, S, K, n)
    const Tensor y = Tensor::from_data({10, 11, 12, 13}, {2, 1, 2, 1});
    const Trajectory T(std::nullopt, x, y, {}, 0.5);
    check(test::close(T.points_at(1), std::vector<double>{2, 3, 6, 7}, 0), b + ": the states");
    check(test::close(T.points_at(0, true), std::vector<double>{10, 12}, 0), b + ": the outputs");
    const std::vector<Tensor> all = T.points();
    check(all.size() == 2 && test::close(all[0], std::vector<double>{0, 1, 4, 5}, 0),
          b + ": the points of every time point");
    check(T.points(true).size() == 2, b + ": the outputs of every time point");
}

/// A time point outside the run, and outputs that are not given.
void wrong_requests(const std::string &b) {
    const Trajectory T(std::nullopt, Tensor::from_data({0, 1}, {2, 1, 1, 1}), std::nullopt, {},
                       1.0);
    check(test::raises([&] { T.points_at(-1); }, Error::wrong_value), b + ": before the start");
    check(test::raises([&] { T.points_at(0, true); }, Error::empty_property), b + ": no outputs");
    // the same with the checks off
    ChecksScope off(false);
    check(test::close(T.points_at(0), std::vector<double>{0.0, 1.0}, 0), b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        points_at_and_points(b);
        wrong_requests(b);
    });
    return test::finish("test_trajectory_points_at");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
