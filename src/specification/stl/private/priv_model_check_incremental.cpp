// priv_model_check_incremental - the verdict of a formula on a reachable set by the online analyzer
//
// An OnlineReachSetAnalyzer of the desugared formula, propagating every 20 observations, observes
// the sets over the steps of R in time order, each over [t_k, t_{k+1}) (the last one closed: the
// next step encloses the time point between them) in the location of R (Lercher and Althoff [1]).
// As soon as the verdict is conclusive the check stops early; otherwise the analyzer propagates
// all at the end. The formula holds if the verdict is true.
//
// Syntax:
//           bool res = priv_model_check_incremental(phi, R);
//
// Inputs:
//           phi - a formula
//           R - a reachable set of one branch
//
// Outputs:
//           res - whether the reachable set is shown to satisfy phi
//
// See also: model_check_reach_set, online_reach_set_analyzer.h
//
// References:
//    [1] F. Lercher and M. Althoff. "Using Four-Valued Signal Temporal Logic for Incremental
//        Verification of Hybrid Systems", CAV 2024.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the incremental method of model_check_reach_set, on one branch

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "specification/stl/private/priv_model_check_incremental.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h" // IWYU pragma: keep
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h" // IWYU pragma: keep
#include "cora/specification/four_valued.h"
#include "cora/specification/online_reach_set_analyzer.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "specification/private/priv_step_interval.h"

#include <cstddef>
#include <cstdint>

using namespace cora::sets;
using cora::dynamics::ReachSet;

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of observations between propagations.
constexpr int64_t kPropagationFrequency = 20;

/// The sets over the steps observed in order; the first conclusive verdict, else inconclusive.
template <class S>
FourValued aux_observe(OnlineReachSetAnalyzer &a, const ReachSet<S> &R) {
    const std::size_t K = R.time_interval.size();
    for (std::size_t k = 0; k < K; ++k) {
        const StlInterval t = priv_step_interval(R, k);
        a.observe_set(Set(R.time_interval[k]), StlInterval(t.lower(), t.upper(), true, k + 1 == K),
                      R.location);
        if (a.get_verdict() != FourValued::inconclusive) {
            return a.get_verdict();
        }
    }
    return FourValued::inconclusive;
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <class S>
bool priv_model_check_incremental(const Stl &phi, const ReachSet<S> &R) {
    // 1. the analyzer of the desugared formula
    OnlineReachSetAnalyzer a(phi.desugar(), kPropagationFrequency);
    // 2. the steps observed, stopping at a conclusive verdict
    FourValued v = aux_observe(a, R);
    // 3. otherwise everything propagated at the end
    if (v == FourValued::inconclusive) {
        a.force_propagation();
        v = a.get_verdict();
    }
    // 4. shown if true
    return v == FourValued::true_;
}

template bool priv_model_check_incremental(const Stl &, const ReachSet<Zonotope> &);
template bool priv_model_check_incremental(const Stl &, const ReachSet<PolyZonotope> &);
template bool priv_model_check_incremental(const Stl &, const ReachSet<Set> &);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
