// priv_model_check_signals - the verdict of a formula on the branches of a reachable set by signals
//
// The formula is put into disjunctive normal form and desugared, and its comparisons become atomic
// propositions (combine_atomic_propositions). A ReachSetAnalyzer, masked to the times the formula
// reads from [0, 1] (masks), gives the Kleene signal of every proposition on every root-to-leaf
// path of R over [0, t_f], t_f the end of the reachable set. The formula holds if its signal
// (evaluate_signal over [0, t_f - maximum_time()]) is true at 0 on every path. Raises
// Error::wrong_value if the reachable set ends before the horizon of the formula.
//
// Syntax:
//           bool res = priv_model_check_signals(phi, R);
//
// Inputs:
//           phi - a formula
//           R - the branches of a reachable set
//
// Outputs:
//           res - whether the reachable set is shown to satisfy phi
//
// See also: model_check_reach_set, reach_set_analyzer.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's reachSet/private/priv_modelCheckingSignals

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "specification/stl/private/priv_model_check_signals.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h" // IWYU pragma: keep
#include "cora/sets/set.h"                         // IWYU pragma: keep
#include "cora/sets/zonotope/zonotope.h"           // IWYU pragma: keep
#include "cora/specification/kleene.h"
#include "cora/specification/reach_set_analyzer.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "specification/private/priv_step_interval.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

using namespace cora::sets;
using cora::dynamics::ReachSet;

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The branches, one that holds a set at one instant alone (an instant jump, a visit at the final
/// time) with that set over a shortest step there: the analyzer reads sets over time.
template <class S>
std::vector<ReachSet<S>> aux_with_instants(std::vector<ReachSet<S>> R) {
    for (ReachSet<S> &b : R) {
        if (!b.time_interval.empty() || b.time_point.empty()) {
            continue;
        }
        const bool timed = !b.time_point_times.empty();
        const double start = b.time.empty() ? 0.0 : b.time[0];
        const double lo = timed ? b.time_point_times[0][0] : start;
        const double hi = timed ? b.time_point_times[0][1] : lo;
        const double width = numerics::kTimeRound * std::max(1.0, std::abs(lo));
        const double from = hi > lo ? lo : std::max(0.0, lo - width);
        b.time_interval = {b.time_point[0]};
        b.time_interval_times = {{from, hi > lo ? hi : std::max(hi, from + width)}};
    }
    return R;
}

/// The end of the reachable set: the latest end of a step over all branches.
template <class S>
double aux_t_final(const std::vector<ReachSet<S>> &R) {
    double t = -std::numeric_limits<double>::infinity();
    for (const ReachSet<S> &b : R) {
        if (!b.time_interval.empty()) {
            t = std::max(t, priv_step_interval(b, b.time_interval.size() - 1).upper());
        }
    }
    return t;
}

/// Raises if the reachable set ends before the formula's horizon.
void aux_check_duration(double t_final, double horizon) {
    if (!(t_final >= horizon)) {
        CORA_FAIL(Error::wrong_value, "the reachable set ends at " + std::to_string(t_final) +
                                          ", before the horizon " + std::to_string(horizon) +
                                          " of the formula");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <class S>
bool priv_model_check_signals(const Stl &phi, const std::vector<ReachSet<S>> &given) {
    // 1. the formula over propositions
    const auto [psi, aps] = phi.disjunctive_normal_form().desugar().combine_atomic_propositions();
    // 2. the branches, with the set of each branch of one instant
    const std::vector<ReachSet<S>> R = aux_with_instants(given);
    // 3. the end of the reachable set, and the duration of the verdict signal
    const double t_final = aux_t_final(R);
    aux_check_duration(t_final, psi.maximum_time());
    const double dur = t_final - psi.maximum_time();
    // 4. the signals of the propositions on every path, masked to where the formula reads them
    const std::vector<KleeneSignals> paths =
        ReachSetAnalyzer(aps, t_final, psi.masks(StlInterval(0.0, 1.0), "any")).analyze(R);
    // 5. true at 0 on every path
    return std::ranges::all_of(paths, [&](const KleeneSignals &sig) {
        return psi.evaluate_signal(dur, sig).at(0.0) == Kleene::true_;
    });
}

template bool priv_model_check_signals(const Stl &, const std::vector<ReachSet<Zonotope>> &);
template bool priv_model_check_signals(const Stl &, const std::vector<ReachSet<PolyZonotope>> &);
template bool priv_model_check_signals(const Stl &, const std::vector<ReachSet<Set>> &);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
