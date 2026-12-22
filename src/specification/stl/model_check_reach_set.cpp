// model_check_reach_set - whether a reachable set satisfies a formula
//
// Three methods decide it, each sound: true means that every trajectory in the reachable set
// satisfies the formula, false that this is not shown.
//   "rtl"         the formula of reachset temporal logic (Roehm et al. [1], Thm. 1): sets that
//                 miss the unsafe sets of each step; one branch with a uniform step, linear
//                 comparisons
//   "signals"     the three-valued signals of the comparisons on every branch (ReachSetAnalyzer),
//                 evaluated as Kleene signals; any number of branches, any comparison
//   "incremental" the online analyzer of four-valued signals (Lercher and Althoff [2]), which
//                 can stop early; one branch
// The second form takes the branches of a hybrid automaton (ReachSet::parent). Raises
// Error::wrong_value for an unknown method, and Error::not_supported for several branches with a
// method other than "signals". A set with NaN that the formula reads is Error::reach_set_explosion.
//
// Syntax:
//           res = phi.model_check_reach_set(R);
//           res = phi.model_check_reach_set(R, method);
//
// Inputs:
//           phi - a formula
//           R - a reachable set, or the branches of one
//           method - "rtl" (default for one set), "signals" (default for branches) or
//             "incremental"
//
// Outputs:
//           res - whether the reachable set is shown to satisfy phi
//
// See also: stl2rtl, evaluate_signal, reach_set_analyzer.h, online_reach_set_analyzer.h
//
// References:
//    [1] H. Roehm et al. "STL Model Checking of Continuous and Hybrid Systems", ATVA 2016.
//    [2] F. Lercher and M. Althoff. "Using Four-Valued Signal Temporal Logic for Incremental
//        Verification of Hybrid Systems", CAV 2024.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl, Florian Lercher
// CORA: specification/@stl/modelCheckReachSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h" // IWYU pragma: keep
#include "cora/sets/set.h"                         // IWYU pragma: keep
#include "cora/sets/zonotope/zonotope.h"           // IWYU pragma: keep
#include "cora/specification/stl.h"
#include "specification/stl/private/priv_model_check_incremental.h"
#include "specification/stl/private/priv_model_check_rtl.h"
#include "specification/stl/private/priv_model_check_signals.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora::sets;
using cora::dynamics::ReachSet;

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises for an unknown method, or several branches with a method that needs one.
void aux_check_inputs(const std::string &method, std::size_t branches) {
    if (!(method == "rtl" || method == "signals" || method == "incremental")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be rtl, signals or incremental, got '" + method + "'");
    }
    if (!(method == "signals" || branches == 1)) {
        CORA_FAIL(Error::not_supported, "the method " + method + " checks one branch, got " +
                                            std::to_string(branches) + "; use method signals");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <class S>
bool Stl::model_check_reach_set(const ReachSet<S> &R, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, 1);
    }

    // 1. the signals of the one branch
    if (method == "signals") {
        return priv_model_check_signals(*this, std::vector<ReachSet<S>>{R});
    }
    // 2. the incremental analyzer, or the formula of reachset temporal logic
    return method == "incremental" ? priv_model_check_incremental(*this, R)
                                   : priv_model_check_rtl(*this, R);
}

// The branches of a hybrid automaton: signals for any number, the other methods for one.
template <class S>
bool Stl::model_check_reach_set(const std::vector<ReachSet<S>> &R,
                                const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, R.size());
    }

    // 1. signals on all branches, the other methods on the one branch
    return method == "signals" ? priv_model_check_signals(*this, R)
                               : model_check_reach_set(R.front(), method);
}

template bool Stl::model_check_reach_set(const ReachSet<Zonotope> &, const std::string &) const;
template bool Stl::model_check_reach_set(const ReachSet<PolyZonotope> &, const std::string &) const;
template bool Stl::model_check_reach_set(const ReachSet<Set> &, const std::string &) const;
template bool Stl::model_check_reach_set(const std::vector<ReachSet<Zonotope>> &,
                                         const std::string &) const;
template bool Stl::model_check_reach_set(const std::vector<ReachSet<PolyZonotope>> &,
                                         const std::string &) const;
template bool Stl::model_check_reach_set(const std::vector<ReachSet<Set>> &,
                                         const std::string &) const;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
