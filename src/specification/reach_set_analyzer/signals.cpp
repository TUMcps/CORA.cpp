// signals - the Kleene signals of the atomic propositions from what an analyzer has marked
//
// The signal of a proposition is true where it was marked possibly true only, false where it was
// marked possibly false only, and unknown where it was marked both or neither.
//
// Syntax:
//           sigs = a.signals();
//
// Inputs:
//           a - the analyzer
//
// Outputs:
//           sigs - the Kleene signal of each proposition by name
//
// See also: analyze, analyze_time_interval

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/reachSetAnalyzer.m:signals
// CORALean: Specification/ReachSetAnalyzer/Operations/Signals.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/finite_kleene_signal_builder.h"
#include "cora/specification/reach_set_analyzer.h"

#include <map>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The Kleene signal of each builder, by name.
KleeneSignals aux_signals(const std::map<std::string, FiniteKleeneSignalBuilder> &builders) {
    KleeneSignals out;
    for (const auto &[name, builder] : builders) {
        out.emplace(name, builder.kleene_signal());
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

KleeneSignals ReachSetAnalyzer::signals() const {
    // check inputs
    InputChecks checks;

    // 1. the signal of each builder, by name
    return aux_signals(builders_);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
