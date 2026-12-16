// get_verdict - the current verdict of an online analyzer
//
// The four-valued signal of the root at time 0: true or false once the observations decide the
// formula, unknown if they cannot, inconclusive while times it depends on are not observed or not
// propagated yet.
//
// Syntax:
//           v = a.get_verdict();
//
// Inputs:
//           a - the analyzer
//
// Outputs:
//           v - the verdict
//
// See also: observe_set, force_propagation

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineReachSetAnalyzer.m:getVerdict
// CORALean: Specification/OnlineReachSetAnalyzer/Operations/GetVerdict.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/online_reach_set_analyzer.h"

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

FourValued OnlineReachSetAnalyzer::get_verdict() const {
    // check inputs
    InputChecks checks;

    // 1. the signal of the root at time 0
    return nodes_.front().signal().at(0.0);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
