// observe_set - a leaf of the formula graph observes a set over a time interval
//
// A constant does nothing. An ap node takes the value of its proposition on the set S in
// location loc: true if S can only satisfy it, false if S can only violate it, unknown if both
// (Lercher and Althoff [1], Alg. 1). The value is set on the signal over I, or kept as a tentative
// observation if tentative (made final by propagate). Raises Error::not_supported for a node that
// is not a leaf, Error::special_error for an interval that starts before a time already taken by a
// parent, and Error::not_defined if S can neither satisfy nor violate the proposition (an empty
// set).
//
// Syntax:
//           n.observe_set(S, I, loc, tentative);
//
// Inputs:
//           n - a leaf node
//           S - the set of the states over I
//           I - the time interval
//           loc - the location of the states (0-based)
//           tentative - whether the observation is kept for later
//
// Outputs:
//           n - the node with the observation
//
// See also: propagate, online_reach_set_analyzer.h
//
// References:
//    [1] F. Lercher and M. Althoff. "Using Four-Valued Signal Temporal Logic for Incremental
//        Verification of Hybrid Systems", CAV 2024.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineAnalyzerNode.m:observeSet
// CORALean: Specification/OnlineAnalyzerNode/Operations/ObserveSet.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/set.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "cora/specification/online_analyzer_node.h"
#include "cora/specification/stl_interval.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether an observation from the start of I reaches back into a time a parent has taken.
bool aux_conflicts(const std::vector<StlInterval> &prop, const StlInterval &I) {
    const StlEndpoint lb = I.infimum();
    for (const StlInterval &p : prop) {
        if (p.is_empty_object()) {
            continue;
        }
        const StlEndpoint ub = p.supremum();
        const bool tie = std::abs(ub.value - lb.value) <= machine_eps();
        if (ub.value > lb.value || (tie && ub.closed && lb.closed)) {
            return true;
        }
    }
    return false;
}

/// Raises for an inner node or an observation of a taken time.
void aux_check_inputs(OnlineNodeType type, const std::vector<StlInterval> &prop,
                      const StlInterval &I) {
    if (!(type == OnlineNodeType::true_ || type == OnlineNodeType::false_ ||
          type == OnlineNodeType::ap)) {
        CORA_FAIL(Error::not_supported, std::string("only leaf nodes observe sets"));
    }
    if (!(!aux_conflicts(prop, I))) {
        CORA_FAIL(Error::special_error, "a parent has already taken a time of " + I.to_string() +
                                            "; observations must come in time order");
    }
}

/// The value of a proposition on a set: true, false, or unknown if the set can do both.
Kleene aux_value(const AtomicProposition &ap, const sets::Set &S, int64_t loc) {
    const bool can_true = ap.can_be_true(S, loc), can_false = ap.can_be_false(S, loc);
    if (!can_true && !can_false) {
        CORA_FAIL(Error::not_defined,
                  std::string("the set can neither satisfy nor violate the proposition"));
    }
    if (can_true && can_false) {
        return Kleene::unknown;
    }
    return can_true ? Kleene::true_ : Kleene::false_;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void OnlineAnalyzerNode::observe_set(const sets::Set &S, const StlInterval &I, int64_t loc,
                                     bool tentative) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type_, prop_, I);
    }

    // 1. a constant observes nothing
    if (type_ != OnlineNodeType::ap) {
        return;
    }
    // 2. the value of the proposition on the set
    const Kleene v = aux_value(*ap_, S, loc);
    // 3. kept for later, or set on the signal at once
    if (tentative) {
        tentative_ = tentative_.observe(I, v);
    } else {
        signal_ = signal_.set(I, from_kleene(v));
    }
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
