// set_propagated - records up to which time a parent has taken the signal of a node
//
// The interval of the parent is replaced by I (of every entry, if the node is shared twice by the
// same parent). With drop_propagated, the times that all parents have taken are made inconclusive
// in the signal: no parent reads them again. Raises Error::wrong_value for an index that is no
// parent of the node, and Error::special_error for an I that is strictly inside the old interval.
//
// Syntax:
//           n.set_propagated(parent, I);
//
// Inputs:
//           n - the node
//           parent - the index of the parent
//           I - the interval up to which the parent has taken the signal
//
// Outputs:
//           n - the node with the interval recorded
//
// See also: propagate, online_reach_set_analyzer.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineAnalyzerNode.m:setPropagated
// CORALean: Specification/OnlineAnalyzerNode/Operations/SetPropagated.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/online_analyzer_node.h"
#include "cora/specification/stl_interval.h"
#include "specification/online_analyzer_node/private/priv_all_prop.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises for no parent of that index, or an interval that shrinks.
void aux_check_inputs(const std::vector<int64_t> &parents, const std::vector<StlInterval> &prop,
                      int64_t parent, const StlInterval &I) {
    if (!(std::ranges::find(parents, parent) != parents.end())) {
        CORA_FAIL(Error::wrong_value, std::to_string(parent) + " is no parent of the node");
    }
    for (std::size_t i = 0; i < parents.size(); ++i) {
        if (parents[i] == parent && !(prop[i] == I || !prop[i].contains(I))) {
            CORA_FAIL(Error::special_error, "the propagated interval must not shrink, from " +
                                                prop[i].to_string() + " to " + I.to_string());
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void OnlineAnalyzerNode::set_propagated(int64_t parent, const StlInterval &I) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(parents_, prop_, parent, I);
    }

    // 1. the interval of the parent replaced
    for (std::size_t i = 0; i < parents_.size(); ++i) {
        if (parents_[i] == parent) {
            prop_[i] = I;
        }
    }
    // 2. the times all parents took dropped from the signal
    if (drop_propagated_) {
        signal_ = signal_.set(priv_all_prop(prop_), FourValued::inconclusive);
    }
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
