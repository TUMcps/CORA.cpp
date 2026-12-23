// priv_holds - whether a set satisfies a timed specification
//
// CORA's check(spec, S, time) of a set: a specification with a time window applies to the sets
// whose time interval meets it; one without applies everywhere. The times are exact sums of the
// step sizes and the windows closed, without a tolerance. The set of a specification is a
// Specification, whose check runs the set's own operations. A polynomial zonotope is checked on
// its zonotope enclosure.
//
// Syntax:
//           bool ok = priv_holds_reach(specs, R, times, to_zonotope);
//
// See also: neur_net_contr_sys.h, reach.cpp, verify.cpp

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: specification/@specification/check.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/exact_time.h"

#include <cstddef>
#include <vector>

namespace cora::dynamics {

/// Whether the window of the specification meets [t0, t1]: closed intervals, exact times.
inline bool priv_in_window(const TimedSpecification &spec, const ExactTime &t0,
                           const ExactTime &t1) {
    return !spec.time || (ExactTime(spec.time->first) <= t1 && t0 <= ExactTime(spec.time->second));
}

/// Whether the set of the step [t0, t1] satisfies the specification (true where it does not
/// apply): a window that is one instant equal to t0 or t1 is checked on the set at that time,
/// else the set over the step. The sets are made only where they are checked.
template <class Start, class Over, class End>
bool priv_holds_step(const TimedSpecification &spec, const ExactTime &t0, const ExactTime &t1,
                     Start start, Over over, End end) {
    if (!priv_in_window(spec, t0, t1)) {
        return true;
    }
    if (spec.time && spec.time->first == spec.time->second) {
        const ExactTime t(spec.time->first);
        if (t <= t0 && t0 <= t) {
            return spec.spec.check(start());
        }
        if (t <= t1 && t1 <= t) {
            return spec.spec.check(end());
        }
    }
    return spec.spec.check(over());
}

/// Whether the reachable sets satisfy the specification at the times `times` of the steps (one
/// more than steps, exact); a window that no step meets is violated, as is a run without steps.
template <class S, class Enclose>
bool priv_holds_reach(const TimedSpecification &spec, const ReachSet<S> &R,
                      const std::vector<ExactTime> &times, Enclose to_zonotope) {
    bool covered = !spec.time && !R.time_interval.empty();
    for (std::size_t j = 0; j < R.time_interval.size(); ++j) {
        const bool ok = priv_holds_step(
            spec, times[j], times[j + 1], [&] { return to_zonotope(R.time_point[j]); },
            [&] { return to_zonotope(R.time_interval[j]); },
            [&] { return to_zonotope(R.time_point[j + 1]); });
        covered = covered || priv_in_window(spec, times[j], times[j + 1]);
        if (!ok) {
            return false;
        }
    }
    return covered;
}

/// Whether the reachable sets satisfy every one of the specifications.
template <class S, class Enclose>
bool priv_holds_reach(const TimedSpecifications &specs, const ReachSet<S> &R,
                      const std::vector<ExactTime> &times, Enclose to_zonotope) {
    for (const TimedSpecification &spec : specs) {
        if (!priv_holds_reach(spec, R, times, to_zonotope)) {
            return false;
        }
    }
    return true;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
