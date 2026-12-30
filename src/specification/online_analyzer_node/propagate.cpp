// propagate - a node of the formula graph updates its signal from its children
//
// A constant does nothing. An ap node makes its tentative observations in make_valid final: their
// conclusive values replace its signal there and they are dropped. An inner node combines the
// signals of its children by its operator (~, the conjunction or disjunction of all, the half-open
// until over its window, phi asked from t on) and merges the result into its signal (Lercher and
// Althoff [1], Alg. 2); its conclusive interval, the times its parents have all taken not counted,
// is returned for the analyzer to pass to the children (set_propagated). Raises Error::wrong_value
// for a number of child signals that does not fit the operator.
//
// Syntax:
//           C = n.propagate(children, make_valid);
//
// Inputs:
//           n - the node
//           children - the signals of the children, in the order of n.children()
//           make_valid - the times whose tentative observations become final (empty: none)
//
// Outputs:
//           n - the node with its signal updated
//           C - the conclusive interval of an inner node; none for a leaf
//
// See also: set_propagated, observe_set, online_reach_set_analyzer.h
//
// References:
//    [1] F. Lercher and M. Althoff. "Using Four-Valued Signal Temporal Logic for Incremental
//        Verification of Hybrid Systems", CAV 2024.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   30-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineAnalyzerNode.m:propagate
// CORALean: Specification/OnlineAnalyzerNode/Operations/Propagate.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "cora/specification/online_analyzer_node.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "specification/online_analyzer_node/private/priv_all_prop.h"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The half-open until of one Kleene refinement: phi at t too, psi at t itself if 0 is in I.
KleeneSignal aux_half_open(const KleeneSignal &lhs, const StlInterval &I, const KleeneSignal &rhs) {
    const KleeneSignal later = lhs & lhs.until(I, rhs);
    const bool zero = !I.is_empty_object() && I.lower() == 0 && I.left_closed();
    return zero ? later | rhs : later;
}

/// The half-open until of the two refinements (inconclusive as false_ and as true_), joined to
/// inconclusive where they differ. And and or of the four-valued signals would lose unknown.
FourValuedSignal aux_until(const FourValuedSignal &lhs, const StlInterval &I,
                           const FourValuedSignal &rhs) {
    const auto refinement = [&](Kleene map) {
        return FourValuedSignal::from_kleene_signal(
            aux_half_open(lhs.to_kleene_signal(map), I, rhs.to_kleene_signal(map)));
    };
    return FourValuedSignal::combine(
        [](const std::vector<FourValued> &v) {
            return v[0] == v[1] ? v[0] : FourValued::inconclusive;
        },
        {refinement(Kleene::false_), refinement(Kleene::true_)});
}

/// The signal of an inner node from the signals of its children.
FourValuedSignal aux_combine(OnlineNodeType type, const std::optional<StlInterval> &window,
                             const std::vector<FourValuedSignal> &c) {
    switch (type) {
    case OnlineNodeType::not_:
        return ~c[0];
    case OnlineNodeType::and_:
        return FourValuedSignal::and_(c);
    case OnlineNodeType::or_:
        return FourValuedSignal::or_(c);
    default:
        return aux_until(c[0], *window, c[1]);
    }
}

/// The number of children an operator needs (0 for a leaf, -1 for at least one).
std::ptrdiff_t aux_arity(OnlineNodeType type) {
    switch (type) {
    case OnlineNodeType::not_:
        return 1;
    case OnlineNodeType::and_:
    case OnlineNodeType::or_:
        return -1;
    case OnlineNodeType::until:
        return 2;
    default:
        return 0;
    }
}

/// Raises for a number of child signals that does not fit the operator.
void aux_check_inputs(OnlineNodeType type, const std::vector<FourValuedSignal> &children) {
    const std::ptrdiff_t k = aux_arity(type), n = std::ssize(children);
    if (!(k == 0 || (k < 0 ? n >= 1 : n == k))) {
        CORA_FAIL(Error::wrong_value,
                  "the operator of the node does not take " + std::to_string(n) + " child signals");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<StlInterval>
OnlineAnalyzerNode::propagate(const std::vector<FourValuedSignal> &children,
                              const StlInterval &make_valid) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type_, children);
    }

    // 1. an ap node makes its tentative observations in make_valid final
    if (type_ == OnlineNodeType::ap && !make_valid.is_empty_object()) {
        signal_ = signal_.merge(tentative_.get_interval(make_valid));
        tentative_ = tentative_.set_invalid(make_valid);
    }
    // 2. a leaf has nothing to pass on
    if (aux_arity(type_) == 0) {
        return std::nullopt;
    }
    // 3. an inner node merges the combination of its children
    signal_ = signal_.merge(aux_combine(type_, interval_, children));
    // 4. its conclusive interval, the times all parents took not counted
    return signal_.conclusive_interval(priv_all_prop(prop_));
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
