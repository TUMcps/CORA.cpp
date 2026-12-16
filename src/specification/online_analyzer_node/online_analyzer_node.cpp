// online_analyzer_node - the constructor of a node of the formula graph of an online analyzer
//
// The node has no children and nothing propagated to its parents; its signal is true for a true
// node, false for a false node and inconclusive for the others, and an ap node starts with no
// tentative observation. Raises Error::wrong_input_in_constructor if an ap node has no proposition
// or an until node no window, if another node has one, or for an index below 0 or a parent below
// -1.
//
// Syntax:
//           OnlineAnalyzerNode n(type, idx, parents);
//           OnlineAnalyzerNode n(type, idx, parents, drop_propagated, ap, interval);
//
// Inputs:
//           type - the operator of the node
//           idx - the index of the node in the graph (0-based)
//           parents - the indices of its parents (-1 for the root)
//           drop_propagated - whether to drop times propagated to all parents; default: true
//           ap - the proposition of an ap node
//           interval - the window of an until node
//
// Outputs:
//           n - the node
//
// See also: online_analyzer_node.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineAnalyzerNode.m:onlineAnalyzerNode
// CORALean: Specification/OnlineAnalyzerNode/Operations/Mk.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/online_analyzer_node.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/tentative_kleene_signal.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The initial signal: true or false for a constant, inconclusive otherwise.
FourValuedSignal aux_init_signal(OnlineNodeType type) {
    const FourValued v = type == OnlineNodeType::true_    ? FourValued::true_
                         : type == OnlineNodeType::false_ ? FourValued::false_
                                                          : FourValued::inconclusive;
    return FourValuedSignal::uniform_signal(v);
}

/// Raises for a missing or superfluous proposition or window, or a bad index.
void aux_check_inputs(OnlineNodeType type, int64_t idx, const std::vector<int64_t> &parents,
                      const std::optional<AtomicProposition> &ap,
                      const std::optional<StlInterval> &interval) {
    if (!((type == OnlineNodeType::ap) == ap.has_value())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "an ap node needs an atomic proposition, and only an ap node takes one");
    }
    if (!((type == OnlineNodeType::until) == interval.has_value())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "an until node needs a window, and only an until node takes one");
    }
    if (!(idx >= 0 && std::ranges::all_of(parents, [](int64_t p) { return p >= -1; }))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the index must be at least 0 and every parent at least -1");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

OnlineAnalyzerNode::OnlineAnalyzerNode(OnlineNodeType type, int64_t idx,
                                       std::vector<int64_t> parents, bool drop_propagated,
                                       std::optional<AtomicProposition> ap,
                                       std::optional<StlInterval> interval)
    : type_(type), idx_(idx), parents_(std::move(parents)), drop_propagated_(drop_propagated),
      signal_(aux_init_signal(type)), ap_(std::move(ap)), interval_(std::move(interval)),
      tentative_(TentativeKleeneSignal::empty_signal()) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type_, idx_, parents_, ap_, interval_);
    }

    // 1. nothing propagated to any parent yet
    prop_.assign(parents_.size(), StlInterval());
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
