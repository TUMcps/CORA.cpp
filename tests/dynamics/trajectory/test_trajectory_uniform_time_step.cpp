// test_trajectory_uniform_time_step - trajectories resampled at a uniform time step
//
// x = t^2 at the times 0, 0.3, 1 resampled at 0, 0.5, 1 is interpolated along the chords; inputs
// of K - 1 points repeat their last one; a negative step is refused.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: global/classes/@trajectory/uniformTimeStepSize.m
// CORA.cpp: coracpp/global/trajectory_data

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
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

/// Resampling is linear.
void resampling_is_linear(const std::string &b) {
    // x = t^2 at the times 0, 0.3, 1: resampled at 0, 0.5, 1 by the chords
    const Trajectory T(Tensor({{1.0}, {2.0}}), Tensor({{0.0}, {0.09}, {1.0}}), std::nullopt,
                       {0.0, 0.3, 1.0});
    const Trajectory R = T.uniform_time_step(0.5);
    const double chord = 0.09 + (1.0 - 0.09) * (0.5 - 0.3) / 0.7;
    check(R.num_steps() == 3 && test::close(*R.x(), {0.0, chord, 1.0}), b + ": the chords");
    // the input of K - 1 points repeats its last one (2 at t = 1), then is interpolated
    check(test::close(*R.u(), {1.0, 2.0, 2.0}), b + ": the inputs");
    check(test::raises([&] { T.uniform_time_step(-1.0); }, Error::wrong_value),
          b + ": a negative step");
    // the same with the checks off
    ChecksScope off(false);
    check(test::close(*T.uniform_time_step(0.5).x(), *R.x(), 0), b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { resampling_is_linear(b); });
    return test::finish("trajectory uniform_time_step");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
