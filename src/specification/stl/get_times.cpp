// get_times - the times at which the identified parts of a formula are evaluated
//
// The formula walks from time 0. next shifts the time, a window operator (finally, globally, until,
// release) turns it into a window (the sum of the windows), and & and | without identifier pass it
// on. The left operand of until and release holds from 0 to the witness, so it has the window
// [0, b]; CORA takes [a, b] there too and misses the times before a. Every identified non-temporal part records the time it is looked at: as a point while no
// window operator has been passed, else as a window. A negation is looked through with the time
// unchanged.
//
// Syntax:
//           times = phi.get_times();
//
// Inputs:
//           phi - a formula whose non-temporal parts carry identifiers (assign_identifiers)
//
// Outputs:
//           times - entry id - 1 holds the points (time_point) and the windows (time_int) of the
//             part with that id; both lists have the same length
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   30-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/getTimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The time a node is looked at: a point, or a window once an operator with a window passed.
struct Time {
    bool point;
    double t;
    StlInterval window;
};

/// The times found for each identifier, in the order of the walk.
struct Collected {
    std::vector<std::vector<double>> points;
    std::vector<std::vector<StlInterval>> windows;
};

/// The time moved by a (next): a point moves, a window shifts.
Time aux_shifted(const Time &time, double a) {
    return time.point ? Time{true, a + time.t, StlInterval()}
                      : Time{false, 0.0, time.window.plus(a)};
}

/// The time under an operator with the window w: the window plus the time (always a window).
Time aux_under(const StlInterval &w, const Time &time) {
    return {false, 0.0, time.point ? w.plus(time.t) : w.plus(time.window)};
}

/// aux_recursive(obj, time): collects the times of the identified atomic parts below the node.
void aux_walk(const Stl &phi, const Time &time, Collected &out) {
    const bool logic = phi.kind() == StlKind::and_ || phi.kind() == StlKind::or_;
    // & and | without an id pass the time to both operands
    if (phi.id() == 0 && logic) {
        aux_walk(phi.lhs(), time, out);
        aux_walk(phi.rhs(), time, out);
    } else if (!phi.temporal()) {
        // an identified part records the time it is looked at
        if (phi.id() == 0) {
            return;
        }
        const std::size_t k = static_cast<std::size_t>(phi.id());
        if (time.point) {
            if (out.points.size() < k) {
                out.points.resize(k);
            }
            out.points[k - 1].push_back(time.t);
        } else {
            if (out.windows.size() < k) {
                out.windows.resize(k);
            }
            out.windows[k - 1].push_back(time.window);
        }
    } else if (phi.kind() == StlKind::next) {
        // next shifts the time
        aux_walk(phi.lhs(), aux_shifted(time, phi.from()), out);
    } else if (phi.kind() == StlKind::until || phi.kind() == StlKind::release) {
        // the left operand holds from time 0 to the witness, the right one at the witness
        aux_walk(phi.lhs(), aux_under(StlInterval(0.0, phi.to()), time), out);
        aux_walk(phi.rhs(), aux_under(phi.interval(), time), out);
    } else {
        // finally, globally; a temporal ~ is looked through (docs/cora-differences.md)
        aux_walk(phi.lhs(), phi.kind() == StlKind::not_ ? time : aux_under(phi.interval(), time),
                 out);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

StlTimes Stl::get_times() const {
    // check inputs
    InputChecks checks;

    // 1. the times found
    Collected out;
    // 2. walk the formula, collecting times and windows
    aux_walk(*this, Time{true, 0.0, StlInterval()}, out);
    // 3. the length of the longer list
    const std::size_t n = std::max(out.points.size(), out.windows.size());
    // 4. pad the points to it
    out.points.resize(n);
    // 5. pad the windows to it
    out.windows.resize(n);
    // 6. windows and points of the formula
    return {out.windows, out.points};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
