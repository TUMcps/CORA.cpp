// observe_set - an online analyzer observes a set over a time interval
//
// Every leaf observes the set S in location loc over I (OnlineAnalyzerNode::observe_set), finally
// or, if make_valid is given, tentatively. After every propagation_frequency observations the
// analyzer propagates, the tentative observations in make_valid made final. An empty I is no
// observation. A set of a class that the propositions cannot intersect raises in the leaves; a
// zonotope bundle is not converted (docs/cora-differences.md). Raises Error::wrong_value for a
// negative location.
//
// Syntax:
//           a.observe_set(S, I);
//           a.observe_set(S, I, loc);
//           a.observe_set(S, I, loc, make_valid);
//
// Inputs:
//           a - the analyzer
//           S - the set of the states over I
//           I - the time interval
//           loc - the location of the states (0-based); optional, default: 0
//           make_valid - the times the next propagation makes final; optional, default: none
//             (the observation is final)
//
// Outputs:
//           a - the analyzer with the observation
//
// See also: get_verdict, force_propagation

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineReachSetAnalyzer.m:observeSet
// CORALean: Specification/OnlineReachSetAnalyzer/Operations/ObserveSet.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/set.h"
#include "cora/specification/online_reach_set_analyzer.h"
#include "cora/specification/stl_interval.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the location is negative.
void aux_check_inputs(int64_t loc) {
    if (loc < 0) {
        CORA_FAIL(Error::wrong_value,
                  "the location must be non-negative, got " + std::to_string(loc));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void OnlineReachSetAnalyzer::observe_set(const sets::Set &S, const StlInterval &I, int64_t loc,
                                         const std::optional<StlInterval> &make_valid) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(loc);
    }

    // 1. an empty interval is no observation
    if (I.is_empty_object()) {
        return;
    }
    // 2. every leaf observes the set, tentatively if make_valid is given
    for (const int64_t l : leaves_) {
        nodes_[static_cast<std::size_t>(l)].observe_set(S, I, loc, make_valid.has_value());
    }
    // 3. one more observation
    ++num_observations_;
    // 4. a propagation every propagation_frequency observations
    if (propagation_frequency_ > 0 && num_observations_ % propagation_frequency_ == 0) {
        propagate(make_valid.value_or(StlInterval()));
    }
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
