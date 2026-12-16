// test_trajectory_from_points - the Trajectory of the points of a simulation
//
// The points x[k] (N, n) per time point become N trajectories of K points, and points_at gives them
// back; leading dimensions are flattened; the outputs come along; a wrong request is described.

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of Trajectory, split from trajectory.cpp
// CORA.cpp: coracpp/global/trajectory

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

/// Two runs of three points: the shape, the times, and the points back.
void points_become_trajectories(const std::string &b) {
    const std::vector<Tensor> x{Tensor({{0.0, 1.0}, {10.0, 11.0}}),
                                Tensor({{2.0, 3.0}, {12.0, 13.0}}),
                                Tensor({{4.0, 5.0}, {14.0, 15.0}})};
    const Trajectory T = Trajectory::from_points(x, {}, 0.5);
    check(T.num_trajectories() == 2 && T.num_samples() == 1 && T.num_steps() == 3,
          b + ": the counts");
    check(T.t().size() == 3 && T.t()[2] == 1.0 && T.time_step() == 0.5, b + ": the times");
    check(test::close(T.points_at(1), std::vector<double>{2, 3, 12, 13}, 0), b + ": points at 1");
    check(test::close(T.x()->slice(2, 2, 3).reshape(Shape{2, 2}), std::vector<double>{4, 5, 14, 15},
                      0),
          b + ": the array");
    check(!T.y().has_value() && !T.locations().has_value(), b + ": no outputs, no locations");
}

/// A batch of runs per leading index is flattened, and the outputs come along.
void batches_are_flattened(const std::string &b) {
    const Tensor a = Tensor::from_data({0, 1, 2, 3}, {2, 2, 1}); // (2, 2, 1)
    const Trajectory T = Trajectory::from_points({a, a + 10.0}, {0.0, 0.25}, std::nullopt, {a, a});
    check(T.num_trajectories() == 4 && T.num_steps() == 2, b + ": a batch of 2 x 2 runs");
    check(test::close(T.points_at(1), std::vector<double>{10, 11, 12, 13}, 0), b + ": the order");
    check(test::close(T.points_at(0, true), std::vector<double>{0, 1, 2, 3}, 0), b + ": outputs");
    const Trajectory L = T.with_locations(Tensor({{0.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}, {1.0, 0.0}}));
    check(L.locations().has_value() && L.num_trajectories() == 4, b + ": the locations");
}

/// Wrong requests are refused, and the checks switch off.
void wrong_requests(const std::string &b) {
    check(test::raises([&] { Trajectory::from_points({}); }, Error::wrong_input_in_constructor),
          b + ": no points");
    const Trajectory T = Trajectory::from_points({Tensor({{0.0}}), Tensor({{1.0}})}, {}, 1.0);
    check(test::raises([&] { T.points_at(2); }, Error::wrong_value),
          b + ": a time point past the end");
    check(test::raises([&] { T.points_at(0, true); }, Error::empty_property), b + ": no outputs");
    ChecksScope off(false);
    check(test::close(T.points_at(1), std::vector<double>{1.0}, 0), b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        points_become_trajectories(b);
        batches_are_flattened(b);
        wrong_requests(b);
    });
    return test::finish("test_trajectory_from_points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
