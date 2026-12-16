// analyze_time_interval - marks the atomic propositions on one set over a time interval
//
// For each proposition whose mask is true somewhere in I (or that has no mask): if the set S in
// location loc can satisfy it (AtomicProposition::can_be_true), it is marked possibly true on I;
// if S can violate it (can_be_false), possibly false on I. Raises Error::wrong_value for an
// interval that is empty or a single point.
//
// Syntax:
//           a.analyze_time_interval(S, loc, I);
//
// Inputs:
//           a - the analyzer
//           S - the set of the states over I
//           loc - the location of the states (0-based)
//           I - the time interval, not a point
//
// Outputs:
//           a - the analyzer with I marked
//
// See also: analyze_single, signals

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/reachSetAnalyzer.m:analyzeTimeInterval
// CORALean: Specification/ReachSetAnalyzer/Operations/AnalyzeTimeInterval.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/set.h"
#include "cora/specification/finite_kleene_signal_builder.h"
#include "cora/specification/reach_set_analyzer.h"
#include "cora/specification/stl_interval.h"

#include <cstdint>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises for an empty or one-point interval.
void aux_check_inputs(const StlInterval &I) {
    if (!(!I.is_empty_object() && I.lower() < I.upper())) {
        CORA_FAIL(Error::wrong_value,
                  "the time interval must contain more than one point, got " + I.to_string());
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void ReachSetAnalyzer::analyze_time_interval(const sets::Set &S, int64_t loc,
                                             const StlInterval &I) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(I);
    }

    // 1. every proposition that its mask lets through: marked as S can make it
    for (const auto &[name, ap] : aps_) {
        const auto mask = masks_.find(name);
        if (mask != masks_.end() && !mask->second.max(I)) {
            continue;
        }
        FiniteKleeneSignalBuilder &builder = builders_.at(name);
        if (ap.can_be_true(S, loc)) {
            builder.set_possibly_true(I);
        }
        if (ap.can_be_false(S, loc)) {
            builder.set_possibly_false(I);
        }
    }
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
