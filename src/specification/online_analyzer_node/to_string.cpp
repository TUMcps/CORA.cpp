// to_string - the label of a node of the formula graph
//
// The operator of the node (true, false, AP, ~, &, |, until), for an until followed by its window
// as StlInterval::to_string writes it, e.g. "until [0, 2]". The online analyzer labels the nodes
// of its graph with it.
//
// Syntax:
//           str = n.to_string();
//
// Inputs:
//           n - the node
//
// Outputs:
//           str - the label
//
// See also: online_analyzer_node.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineAnalyzerNode.m:toStr

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/online_analyzer_node.h"

#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The label of a node type.
std::string aux_symbol(OnlineNodeType type) {
    switch (type) {
    case OnlineNodeType::true_:
        return "true";
    case OnlineNodeType::false_:
        return "false";
    case OnlineNodeType::ap:
        return "AP";
    case OnlineNodeType::not_:
        return "~";
    case OnlineNodeType::and_:
        return "&";
    case OnlineNodeType::or_:
        return "|";
    case OnlineNodeType::until:
        return "until";
    }
    CORA_FAIL(Error::report_to_dev, std::string("unknown node type"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string OnlineAnalyzerNode::to_string() const {
    // check inputs
    InputChecks checks;

    // 1. the operator, with its window for an until
    const std::string op = aux_symbol(type_);
    return interval_ ? op + " " + interval_->to_string() : op;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
