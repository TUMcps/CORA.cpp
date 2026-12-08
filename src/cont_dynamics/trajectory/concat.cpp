// concat - trajectories of several objects as one, the shorter ones padded with NaN
//
// CORA keeps a test suite as an array of trajectory objects of their own lengths and pads the
// shorter ones with NaN where it stacks them (priv_conform_white, computeOutputDev); here the
// padding happens once, when the suite is built. The parts share the sampling time, the number of
// realizations and the dimensions.
//
// Syntax:
//           Trajectory S = Trajectory::concat({T1, T2});
//
// Inputs:
//           parts - the trajectories, at least one
//
// Outputs:
//           S - all trajectories, the time vector of the longest
//
// See also: Trajectory

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's arrays of trajectory objects are one batched object here

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The array a padded with NaN along `axis` to `length` entries.
Tensor aux_pad(const Tensor &a, int axis, int64_t length) {
    const int64_t have = a.shape()[axis];
    if (have >= length) {
        return a;
    }
    std::vector<int64_t> shape = a.shape();
    shape[std::size_t(axis)] = length - have;
    return Tensor::concat({a, a.full_like(Shape(shape), std::numeric_limits<double>::quiet_NaN())},
                          axis);
}

/// The arrays of one kind joined along the trajectories: each padded by the time points its
/// trajectory lacks to the longest (K), arrays of one time point (initial states) left as they are.
std::optional<Tensor> aux_join(const std::vector<Trajectory> &parts,
                               const std::optional<Tensor> &(Trajectory::*get)() const noexcept,
                               int axis, int64_t K, const char *what) {
    const bool any = std::any_of(parts.begin(), parts.end(),
                                 [&](const Trajectory &T) { return (T.*get)().has_value(); });
    if (!any) {
        return std::nullopt;
    }
    bool all_initial = true;
    int64_t length = 0;
    for (const Trajectory &T : parts) {
        if (!(T.*get)()) {
            CORA_FAIL(Error::wrong_value,
                      std::string("concat: every part needs ") + what + " if one has it");
        }
        // the time points a part lacks to the longest are added to its own
        const int64_t have = (T.*get)()->shape()[axis];
        all_initial = all_initial && have == 1;
        length = std::max(length, have + K - T.num_steps());
    }
    if (all_initial) {
        length = 1;
    }
    std::vector<Tensor> padded;
    padded.reserve(parts.size());
    for (const Trajectory &T : parts) {
        padded.push_back(aux_pad(*(T.*get)(), axis, length));
    }
    return Tensor::concat(padded, 0);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if there is no part, or the parts differ in sampling time.
void aux_check_inputs(const std::vector<Trajectory> &parts) {
    if (!(!parts.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("concat: give at least one trajectory"));
    }
    for (const Trajectory &T : parts) {
        if (!(std::abs(T.time_step() - parts.front().time_step()) <= numerics::kSamplingMatch)) {
            CORA_FAIL(Error::wrong_value,
                      std::string("concat: the parts must share the sampling time"));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory Trajectory::concat(const std::vector<Trajectory> &parts) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(parts);
    }

    // 1. the longest part carries the times
    const Trajectory *longest = &parts.front();
    // 2. find it
    for (const Trajectory &T : parts) {
        if (T.num_steps() > longest->num_steps()) {
            longest = &T;
        }
    }

    // 3. its number of time points
    const int64_t K = longest->num_steps();
    // 4. the inputs joined, along the time axis (1 for the inputs, 2 for states and outputs)
    std::optional<Tensor> u = aux_join(parts, &Trajectory::u, 1, K, "u");
    // 5. the states joined
    std::optional<Tensor> x = aux_join(parts, &Trajectory::x, 2, K, "x");
    // 6. the outputs joined
    std::optional<Tensor> y = aux_join(parts, &Trajectory::y, 2, K, "y");
    // 7. the joined trajectory
    return Trajectory(u, x, y, longest->t(), longest->time_step(), longest->name());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
