// force_propagation - an online analyzer propagates now, all tentative observations made final
//
// The propagation runs regardless of the propagation frequency, with make_valid = [0, inf): every
// tentative observation becomes final. Called after the last observation, it gives the final
// verdict.
//
// Syntax:
//           a.force_propagation();
//
// Inputs:
//           a - the analyzer
//
// Outputs:
//           a - the analyzer with the signals updated
//
// See also: observe_set, get_verdict

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineReachSetAnalyzer.m:forcePropagation
// CORALean: Specification/OnlineReachSetAnalyzer/Operations/ForcePropagation.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/online_reach_set_analyzer.h"
#include "cora/specification/stl_interval.h"

#include <limits>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

void OnlineReachSetAnalyzer::force_propagation() {
    // check inputs
    InputChecks checks;

    // 1. a propagation that makes every time final
    propagate(StlInterval(0.0, std::numeric_limits<double>::infinity()));
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
