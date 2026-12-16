// test_trajectory - the constructor of trajectory: the batched ranks, the times and the checks
//
// The arrays of one trajectory get their leading axes, the times come from the sampling time;
// wrong formats are refused as CORA's constructor refuses them, and pass with the checks off.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: global/classes/@trajectory/trajectory.m
// CORA.cpp: coracpp/global/trajectory

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Ranks and times.
void ranks_and_times(const std::string &b) {
    // one trajectory of three time points: x (K, n), u (K - 1, m)
    const Trajectory T(Tensor({{1.0}, {2.0}}), Tensor({{0.0, 1.0}, {1.0, 2.0}, {3.0, 5.0}}),
                       std::nullopt, {0.0, 0.5, 1.0});
    check(T.num_trajectories() == 1 && T.num_samples() == 1 && T.num_steps() == 3,
          b + ": the counts");
    check(T.x()->shape() == std::vector<int64_t>{1, 1, 3, 2} &&
              T.u()->shape() == std::vector<int64_t>{1, 2, 1},
          b + ": the batched ranks");
    check(test::close(T.time_step(), 0.5) && T.constant_time_step(), b + ": the mean step");
    check(test::close(T.initial_state(), {0.0, 1.0}), b + ": the initial state");
    // the times from the sampling time
    const Trajectory S(std::nullopt, std::nullopt, Tensor({{1.0}, {2.0}, {4.0}, {8.0}}), {}, 0.25);
    check(S.t().size() == 4 && test::close(S.t()[3], 0.75), b + ": t from the sampling time");
}

/// Wrong formats are refused.
void wrong_formats_are_refused(const std::string &b) {
    // y must have every time point, u K or K - 1, and the realizations one initial state
    check(test::raises(
              [] {
                  Trajectory(Tensor({{1.0}, {2.0}, {3.0}, {4.0}}), Tensor({{0.0}, {1.0}}),
                             std::nullopt);
              },
              Error::wrong_input_in_constructor),
          b + ": u longer than x");
    const Tensor two = Tensor::from_data({0.0, 1.0, 1.0, 2.0}, {2, 2, 1}); // S = 2, x0 = 0 and 1
    check(test::raises([&] { Trajectory(std::nullopt, two, std::nullopt); },
                       Error::wrong_input_in_constructor),
          b + ": two initial states");
    check(test::raises(
              [] { Trajectory(std::nullopt, Tensor({{0.0}, {1.0}}), std::nullopt, {1.0, 0.5}); },
              Error::wrong_input_in_constructor),
          b + ": decreasing times");
    // the same object without the checks
    ChecksScope off(false);
    const Trajectory T(std::nullopt, Tensor({{0.0}, {1.0}}), std::nullopt, {0.0, 0.5});
    check(T.num_steps() == 2, b + ": the checks off");
}

/// The constructor and the operations refuse wrong arguments; each message names the function the
/// user called.
void refusals() {
    // states at three points, sampled at 0.1 and at 0.2, one state only, and inputs only
    const Trajectory T(std::nullopt, Tensor::zeros({3, 2}), std::nullopt, {}, 0.1);
    const Trajectory slower(std::nullopt, Tensor::zeros({3, 2}), std::nullopt, {}, 0.2);
    const Trajectory one(std::nullopt, Tensor::zeros({1, 2}), std::nullopt, {}, 0.1);
    const Trajectory inputs(Tensor::zeros({3, 1}), std::nullopt, std::nullopt, {}, 0.1);
    const Error::Id ctor = Error::wrong_input_in_constructor, value = Error::wrong_value;
    test::refuses_all({
        {"inputs of four axes",
         [] { Trajectory(Tensor::zeros({1, 1, 1, 1}), std::nullopt, std::nullopt, {}, 0.1); }, ctor,
         "Trajectory"},
        {"outputs at two of three points",
         [] { Trajectory(std::nullopt, Tensor::zeros({3, 2}), Tensor::zeros({2, 1}), {}, 0.1); },
         ctor, "Trajectory"},
        // two times for three points, and the cases below it
        {"two times for three points",
         [] { Trajectory(std::nullopt, Tensor::zeros({3, 2}), std::nullopt, {0.0, 1.0}); }, ctor,
         "Trajectory"},
        {"concat of two sampling times", [&] { Trajectory::concat({T, slower}); }, value,
         "Trajectory.concat"},
        {"data_points of one point", [&] { one.data_points(); }, value, "Trajectory.data_points"},
        {"initial_state without states", [&] { inputs.initial_state(); }, Error::empty_property,
         "Trajectory.initial_state"},
        {"uniform_time_step of one point", [&] { one.uniform_time_step(); }, value,
         "Trajectory.uniform_time_step"},
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        ranks_and_times(b);
        wrong_formats_are_refused(b);
    });
    refusals();
    return test::finish("trajectory");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
