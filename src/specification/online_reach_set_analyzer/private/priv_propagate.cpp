// priv_propagate - the observations of an online analyzer propagated up its graph
//
// Starting at the root, the children of a node are propagated before it (Lercher and Althoff [1],
// Alg. 2), those not propagated when the node is reached, in the order of their indices: a node
// updates its signal from those of its children (OnlineAnalyzerNode::propagate), tentative
// observations in make_valid becoming final, and passes its conclusive interval to its children
// (set_propagated).
//
// Syntax:
//           a.propagate(make_valid);
//
// Inputs:
//           a - the analyzer
//           make_valid - the times whose tentative observations become final (empty: none)
//
// Outputs:
//           a - the analyzer with the signals updated
//
// See also: observe_set, force_propagation
//
// References:
//    [1] F. Lercher and M. Althoff. "Using Four-Valued Signal Temporal Logic for Incremental
//        Verification of Hybrid Systems", CAV 2024.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's private methods propagate and propagateRec of onlineReachSetAnalyzer

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/online_analyzer_node.h"
#include "cora/specification/online_reach_set_analyzer.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Propagates node idx after its children that are not propagated yet.
void aux_propagate(std::vector<OnlineAnalyzerNode> &nodes, std::vector<bool> &done, int64_t idx,
                   const StlInterval &make_valid) {
    const auto i = static_cast<std::size_t>(idx);
    // the children not propagated yet, listed sorted before any is propagated (as CORA's setdiff)
    std::vector<int64_t> todo;
    for (const int64_t c : nodes[i].children()) {
        if (!done[static_cast<std::size_t>(c)]) {
            todo.push_back(c);
        }
    }
    std::ranges::sort(todo);
    todo.erase(std::ranges::unique(todo).begin(), todo.end());
    for (const int64_t c : todo) {
        aux_propagate(nodes, done, c, make_valid);
    }
    // the node from the signals of its children, its conclusive interval passed back to them
    std::vector<FourValuedSignal> signals;
    for (const int64_t c : nodes[i].children()) {
        signals.push_back(nodes[static_cast<std::size_t>(c)].signal());
    }
    const std::optional<StlInterval> conc = nodes[i].propagate(signals, make_valid);
    if (conc) {
        for (const int64_t c : nodes[i].children()) {
            nodes[static_cast<std::size_t>(c)].set_propagated(idx, *conc);
        }
    }
    done[i] = true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void OnlineReachSetAnalyzer::propagate(const StlInterval &make_valid) {
    // 1. nothing propagated yet, then from the root down
    std::vector<bool> done(nodes_.size(), false);
    aux_propagate(nodes_, done, 0, make_valid);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
