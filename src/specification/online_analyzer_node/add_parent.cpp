// add_parent - registers a parent of a node of the formula graph
//
// The index is appended to the parents, with nothing propagated to it yet. A node shared by
// several subformulas has several parents. Raises Error::wrong_value for an index below -1
// (the root).
//
// Syntax:
//           n.add_parent(parent);
//
// Inputs:
//           n - the node
//           parent - the index of the parent
//
// Outputs:
//           n - the node with the parent added
//
// See also: online_analyzer_node.h, online_reach_set_analyzer.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineAnalyzerNode.m:addParent

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/online_analyzer_node.h"

#include <cstdint>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the index is out of range.
void aux_check_inputs(int64_t parent) {
    if (parent < -1) {
        CORA_FAIL(Error::wrong_value,
                  "a parent index must be at least -1 (the root), got " + std::to_string(parent));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void OnlineAnalyzerNode::add_parent(int64_t parent) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(parent);
    }

    // 1. appended to the parents, nothing propagated to it
    parents_.push_back(parent);
    prop_.emplace_back();
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
