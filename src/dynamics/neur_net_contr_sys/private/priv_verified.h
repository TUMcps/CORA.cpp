// priv_verified - whether the sets of a reach prove the specifications of a verify
//
// A reach that completed and whose sets satisfy every specification on every step, at the exact
// times of the steps; recorded for the tests' trace.
//
// Syntax:
//           bool ok = priv_verified(sys, specs, R, options, t_final);
//
// See also: priv_holds.h, verify.cpp, priv_falsify.cpp

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contDynamics/@neurNetContrSys/verify.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/neur_net_contr_sys/private/priv_closed_loop.h"
#include "dynamics/neur_net_contr_sys/private/priv_holds.h"

namespace cora::dynamics {

/// Adds a verdict to the tests' record, if one is set (priv_trace_verify).
void priv_record_verdict(bool ok);

/// The enclosing zonotope of a set.
inline sets::Zonotope priv_enclosing(const sets::Zonotope &Z) { return Z; }
inline sets::Zonotope priv_enclosing(const sets::PolyZonotope &P) { return P.zonotope(); }

/// Whether the reach completed and its sets satisfy the specifications.
template <class S>
bool priv_verified(const NeurNetContrSys &sys, const TimedSpecifications &specs,
                   const ReachSet<S> &R, const ClosedLoopOptions &options, double t_final) {
    const std::vector<ExactTime> times =
        priv_closed_loop_times(sys.dt(), options.plant.time_step, t_final, R.time_interval.size());
    const bool ok = R.completed &&
                    priv_holds_reach(specs, R, times, [](const S &s) { return priv_enclosing(s); });
    priv_record_verdict(ok);
    return ok;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
