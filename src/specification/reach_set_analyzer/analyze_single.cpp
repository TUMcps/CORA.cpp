// analyze_single - marks the atomic propositions on the sets over the steps of a reachable set
//
// Every set over a step of R (time_interval) is analyzed in the location of R over the time
// interval of its step (time_interval_times where a jump recorded them, else the step times).
// The sets at the time points are not read: the sets over the steps enclose them. A reachable
// set in discrete time has no sets over steps and marks nothing. A step whose time interval has
// at most one point raises Error::wrong_value.
//
// Syntax:
//           a.analyze_single(R);
//
// Inputs:
//           a - the analyzer
//           R - a reachable set of one branch
//
// Outputs:
//           a - the analyzer with the steps of R marked
//
// See also: analyze, analyze_time_interval

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/reachSetAnalyzer.m:analyzeSingle
// CORALean: Specification/ReachSetAnalyzer/Operations/AnalyzeSingle.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h" // IWYU pragma: keep
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h" // IWYU pragma: keep
#include "cora/specification/reach_set_analyzer.h"
#include "cora/specification/stl_interval.h"
#include "specification/private/priv_step_interval.h"

#include <cstddef>
#include <string>

using namespace cora::sets;
using cora::dynamics::ReachSet;

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the time interval of a step has at most one point.
template <class S>
void aux_check_inputs(const ReachSet<S> &R) {
    for (std::size_t k = 0; k < R.time_interval.size(); ++k) {
        const StlInterval I = priv_step_interval(R, k);
        if (!(!I.is_empty_object() && I.lower() < I.upper())) {
            CORA_FAIL(Error::wrong_value, "the time interval of step " + std::to_string(k) +
                                              " must contain more than one point, got " +
                                              I.to_string());
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <class S>
void ReachSetAnalyzer::analyze_single(const ReachSet<S> &R) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(R);
    }

    // 1. each set over a step, in the location of R
    for (std::size_t k = 0; k < R.time_interval.size(); ++k) {
        analyze_time_interval(Set(R.time_interval[k]), R.location, priv_step_interval(R, k));
    }
}

template void ReachSetAnalyzer::analyze_single(const ReachSet<Zonotope> &);
template void ReachSetAnalyzer::analyze_single(const ReachSet<PolyZonotope> &);
template void ReachSetAnalyzer::analyze_single(const ReachSet<Set> &);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
