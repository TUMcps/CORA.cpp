// online_reach_set_analyzer - the constructor: the graph of the nodes of a formula
//
// The formula is desugared (true, false, comparisons, propositions, ~, &, | and until remain) and
// parsed depth-first into nodes, node 0 the root with the pseudo-parent -1. A subformula met again
// (by its text) is not parsed twice: its node gets one more parent. A comparison becomes an ap node
// of the proposition of its set (Stl::convert2set), a proposition an ap node of its own. The leaves
// are the nodes without children. Raises Error::wrong_input_in_constructor for a negative
// propagation frequency.
//
// Syntax:
//           OnlineReachSetAnalyzer a(phi);
//           OnlineReachSetAnalyzer a(phi, propagation_frequency);
//           OnlineReachSetAnalyzer a(phi, propagation_frequency, drop_propagated);
//
// Inputs:
//           phi - a formula over comparisons and atomic propositions
//           propagation_frequency - the number of observations between propagations; default: 1
//           drop_propagated - whether nodes drop the times their parents took; default: true
//
// Outputs:
//           a - the analyzer, nothing observed
//
// See also: online_reach_set_analyzer.h, online_analyzer_node.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineReachSetAnalyzer.m:onlineReachSetAnalyzer
// CORALean: Specification/OnlineReachSetAnalyzer/Operations/Mk.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/online_reach_set_analyzer.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/online_analyzer_node.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The graph being built: the nodes and the node of each subformula met, by its text.
struct Graph {
    std::vector<OnlineAnalyzerNode> &nodes;
    std::map<std::string, int64_t> cache;
    bool drop;
};

/// The type of the node of a desugared formula.
OnlineNodeType aux_type(const Stl &phi) {
    switch (phi.kind()) {
    case StlKind::true_:
        return OnlineNodeType::true_;
    case StlKind::false_:
        return OnlineNodeType::false_;
    case StlKind::comparison:
    case StlKind::proposition:
        return OnlineNodeType::ap;
    case StlKind::not_:
        return OnlineNodeType::not_;
    case StlKind::and_:
        return OnlineNodeType::and_;
    case StlKind::or_:
        return OnlineNodeType::or_;
    case StlKind::until:
        return OnlineNodeType::until;
    default:
        CORA_FAIL(Error::report_to_dev,
                  "desugar left an operator without a node: " + phi.to_string());
    }
}

/// The proposition of a leaf: its own, or that of the set of a comparison.
std::optional<AtomicProposition> aux_ap(const Stl &phi) {
    if (phi.kind() == StlKind::proposition) {
        return phi.atomic_proposition();
    }
    if (phi.kind() == StlKind::comparison) {
        return AtomicProposition(phi.convert2set());
    }
    return std::nullopt;
}

/// Adds the node of phi below parent (-1: none), or one more parent to its node if met before.
void aux_parse(const Stl &phi, int64_t parent, Graph &g) {
    const std::string key = phi.to_string();
    const auto hit = g.cache.find(key);
    if (hit != g.cache.end()) {
        g.nodes[static_cast<std::size_t>(hit->second)].add_parent(parent);
        g.nodes[static_cast<std::size_t>(parent)].add_child(hit->second);
        return;
    }
    // a new node, registered with its parent and in the cache
    const auto me = static_cast<int64_t>(g.nodes.size());
    if (parent != -1) {
        g.nodes[static_cast<std::size_t>(parent)].add_child(me);
    }
    g.cache.emplace(key, me);
    const OnlineNodeType type = aux_type(phi);
    const std::optional<StlInterval> window =
        type == OnlineNodeType::until ? std::optional<StlInterval>(phi.interval()) : std::nullopt;
    g.nodes.emplace_back(type, me, std::vector<int64_t>{parent}, g.drop, aux_ap(phi), window);
    // its operands
    if (type == OnlineNodeType::not_ || type == OnlineNodeType::and_ ||
        type == OnlineNodeType::or_ || type == OnlineNodeType::until) {
        aux_parse(phi.lhs(), me, g);
    }
    if (type == OnlineNodeType::and_ || type == OnlineNodeType::or_ ||
        type == OnlineNodeType::until) {
        aux_parse(phi.rhs(), me, g);
    }
}

/// Raises for a negative propagation frequency.
void aux_check_inputs(int64_t propagation_frequency) {
    if (!(propagation_frequency >= 0)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the propagation frequency must be non-negative, got " +
                      std::to_string(propagation_frequency));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

OnlineReachSetAnalyzer::OnlineReachSetAnalyzer(const Stl &phi, int64_t propagation_frequency,
                                               bool drop_propagated)
    : propagation_frequency_(propagation_frequency) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(propagation_frequency);
    }

    // 1. the graph of the desugared formula, the root first
    Graph g{nodes_, {}, drop_propagated};
    aux_parse(phi.desugar(), -1, g);
    // 2. the leaves: the nodes without children
    for (const OnlineAnalyzerNode &n : nodes_) {
        if (n.children().empty()) {
            leaves_.push_back(n.idx());
        }
    }
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
