// reach_set_analyzer - the constructor of an analyzer of atomic propositions on reachable sets
//
// Every proposition gets a builder of duration dur with nothing marked. Raises
// Error::wrong_input_in_constructor for a dur that is negative or NaN, and for a mask without a
// proposition of its name.
//
// Syntax:
//           ReachSetAnalyzer a(aps, dur);
//           ReachSetAnalyzer a(aps, dur, masks);
//
// Inputs:
//           aps - the atomic propositions by name
//           dur - the duration of the signals, non-negative
//           masks - the times at which each proposition matters; optional, default: all times
//
// Outputs:
//           a - the analyzer, nothing marked yet
//
// See also: reach_set_analyzer.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/reachSetAnalyzer.m:reachSetAnalyzer
// CORALean: Specification/ReachSetAnalyzer/Operations/Mk.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/reach_set_analyzer.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_kleene_signal_builder.h"
#include "cora/specification/finite_signal.h"

#include <map>
#include <string>
#include <utility>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises for a negative or NaN duration, or a mask of no proposition.
void aux_check_inputs(const std::map<std::string, AtomicProposition> &aps, double dur,
                      const std::map<std::string, FiniteSignal<bool>> &masks) {
    if (!(dur >= 0)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the duration must be non-negative, got " + std::to_string(dur));
    }
    for (const auto &[name, mask] : masks) {
        if (!aps.contains(name)) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "the mask " + name + " belongs to no atomic proposition");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSetAnalyzer::ReachSetAnalyzer(std::map<std::string, AtomicProposition> aps, double dur,
                                   std::map<std::string, FiniteSignal<bool>> masks)
    : aps_(std::move(aps)), masks_(std::move(masks)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(aps_, dur, masks_);
    }

    // 1. one builder per proposition, nothing marked
    for (const auto &[name, ap] : aps_) {
        builders_.emplace(name, FiniteKleeneSignalBuilder(dur));
    }
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
