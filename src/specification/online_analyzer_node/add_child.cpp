// add_child - registers a child of a node of the formula graph
//
// The index is appended to the children; the graph of the analyzer keeps the order of the
// operands. Raises Error::wrong_value for a negative index.
//
// Syntax:
//           n.add_child(child);
//
// Inputs:
//           n - the node
//           child - the index of the child
//
// Outputs:
//           n - the node with the child added
//
// See also: online_analyzer_node.h, online_reach_set_analyzer.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineAnalyzerNode.m:addChild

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
void aux_check_inputs(int64_t child) {
    if (child < 0) {
        CORA_FAIL(Error::wrong_value,
                  "a child index must be non-negative, got " + std::to_string(child));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void OnlineAnalyzerNode::add_child(int64_t child) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(child);
    }

    // 1. appended to the children
    children_.push_back(child);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
