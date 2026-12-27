// first_violation - where a list of specifications is violated first
//
// The specifications are checked in their order (Specification::check), and the first one that does
// not hold gives the answer: its index and the first step, point or sample at which it fails. If
// each of them holds by itself, the window of the specification meets nothing, or the run stopped
// before it; then the step is -1.
//
// Syntax:
//           auto at = first_violation(specs, S);
//           auto at = first_violation(specs, S, time);
//           auto at = first_violation(specs, points);
//           auto at = first_violation(specs, points, times);
//           auto at = first_violation(specs, trajectory);
//           auto at = first_violation(specs, R);
//
// Inputs:
//           specs - a list of specifications
//           S - a set
//           time - the time [t0, t1] that S exists over; needed for a specification with a window
//           points - points (N, n), one per row
//           times - the time of each point: none, one for all, or one per point (N)
//           trajectory - trajectories with states x
//           R - a reachable set
//
// Outputs:
//           at - the index of the specification and of what violates it (0-based), or none
//
// See also: Specification::check

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Mark Wetzlinger
// CORA: specification/@specification/check.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h" // IWYU pragma: keep (the sets of R)
#include "cora/sets/zonotope/zonotope.h"           // IWYU pragma: keep (the sets of R)
#include "cora/specification/specification.h"
#include "specification/private/priv_runs.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The index and the specification of the first that `holds` denies.
template <class F>
std::optional<std::size_t> aux_first(const std::vector<Specification> &specs, const F &holds) {
    for (std::size_t i = 0; i < specs.size(); ++i) {
        if (!holds(specs[i])) {
            return i;
        }
    }
    return std::nullopt;
}

/// The first point that violates the specification; -1 if none does.
int64_t aux_first_point(const Specification &spec, const Tensor &points,
                        const std::vector<double> &times) {
    for (int64_t k = 0; k < points.size(0); ++k) {
        const std::vector<double> at = times.size() == std::size_t(points.size(0))
                                           ? std::vector<double>{times[std::size_t(k)]}
                                           : times;
        if (!spec.check_points(points.slice(0, k, k + 1), at)) {
            return k;
        }
    }
    return -1;
}

/// The first step whose set violates the specification; -1 if none does.
template <class S>
int64_t aux_first_step(const Specification &spec, const dynamics::ReachSet<S> &R) {
    const bool intervals = !R.time_interval.empty();
    const std::vector<S> &sets = intervals ? R.time_interval : R.time_point;
    for (std::size_t j = 0; j < sets.size(); ++j) {
        const sets::ContSet &set = sets[j];
        const bool holds =
            spec.time()
                ? spec.check(set, {priv_step_time(R, j), priv_step_time(R, intervals ? j + 1 : j)})
                : spec.check(set);
        if (!holds) {
            return int64_t(j);
        }
    }
    return -1;
}

/// The first sample that violates the specification with the index i, which the trajectory does; no
/// sample if a run has none in the window.
Violation aux_first_sample(int64_t i, const Specification &spec,
                           const dynamics::Trajectory &trajectory) {
    const std::vector<Run> runs = priv_runs(*trajectory.x(), trajectory.t());
    for (std::size_t r = 0; r < runs.size(); ++r) {
        const int64_t k = aux_first_point(spec, runs[r].points, runs[r].times);
        if (k >= 0) {
            return {.specification = i,
                    .step = k,
                    .trajectory = int64_t(r) / trajectory.num_samples(),
                    .sample = int64_t(r) % trajectory.num_samples()};
        }
    }
    return {.specification = i};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<Violation> first_violation(const std::vector<Specification> &specs,
                                         const sets::ContSet &R,
                                         const std::optional<TimeSpan> &time) {
    // 1. the first specification that the set violates
    const auto i = aux_first(specs, [&](const Specification &spec) {
        return time ? spec.check(R, *time) : spec.check(R);
    });
    // 2. a set has no steps
    return i ? std::optional<Violation>({.specification = int64_t(*i)}) : std::nullopt;
}

std::optional<Violation> first_violation(const std::vector<Specification> &specs,
                                         const Tensor &points, const std::vector<double> &times) {
    // 1. the first specification that a point violates
    const auto i = aux_first(
        specs, [&](const Specification &spec) { return spec.check_points(points, times); });
    // 2. and that point
    return i ? std::optional<Violation>({.specification = int64_t(*i),
                                         .step = aux_first_point(specs[*i], points, times)})
             : std::nullopt;
}

std::optional<Violation> first_violation(const std::vector<Specification> &specs,
                                         const dynamics::Trajectory &trajectory) {
    // 1. the first specification that a trajectory violates
    const auto i =
        aux_first(specs, [&](const Specification &spec) { return spec.check(trajectory); });
    // 2. and the first point of the first run that violates it
    return i ? std::optional<Violation>(aux_first_sample(int64_t(*i), specs[*i], trajectory))
             : std::nullopt;
}

template <class S>
std::optional<Violation> first_violation(const std::vector<Specification> &specs,
                                         const dynamics::ReachSet<S> &R) {
    // 1. the first specification that the reachable set violates
    const auto i = aux_first(specs, [&](const Specification &spec) { return spec.check(R); });
    // 2. and the first step at which it does
    return i ? std::optional<Violation>(
                   {.specification = int64_t(*i), .step = aux_first_step(specs[*i], R)})
             : std::nullopt;
}

// The reachable sets of every representation that a system returns.
template std::optional<Violation> first_violation(const std::vector<Specification> &,
                                                  const dynamics::ReachSet<sets::Zonotope> &);
template std::optional<Violation> first_violation(const std::vector<Specification> &,
                                                  const dynamics::ReachSet<sets::PolyZonotope> &);
template std::optional<Violation> first_violation(const std::vector<Specification> &,
                                                  const dynamics::ReachSet<sets::Set> &);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
