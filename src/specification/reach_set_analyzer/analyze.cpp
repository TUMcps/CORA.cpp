// analyze - the Kleene signals of the atomic propositions on every path of a reachable set
//
// The branches R form a forest: ReachSet::parent names the branch whose jump started a branch (-1
// for a root). Each root-to-leaf path is analyzed by a copy of the analyzer, branch by branch
// (analyze_single), and gives the signals of its propositions; the paths come in depth-first
// order, the children of a branch in the order of R. The analyzer itself is not changed.
//
// Syntax:
//           sigs = a.analyze(R);
//
// Inputs:
//           a - the analyzer
//           R - the branches of a reachable set (one branch for a continuous system)
//
// Outputs:
//           sigs - the signals of each root-to-leaf path
//
// See also: analyze_single, signals, model_check_reach_set

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/reachSetAnalyzer.m:analyze
// CORALean: Specification/ReachSetAnalyzer/Operations/AnalyzeTree.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h" // IWYU pragma: keep
#include "cora/sets/set.h"                         // IWYU pragma: keep
#include "cora/sets/zonotope/zonotope.h"           // IWYU pragma: keep
#include "cora/specification/reach_set_analyzer.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora::sets;
using cora::dynamics::ReachSet;

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The branches started by branch i (-1: the roots).
template <class S>
std::vector<int64_t> aux_children(const std::vector<ReachSet<S>> &R, int64_t i) {
    std::vector<int64_t> c;
    for (std::size_t j = 0; j < R.size(); ++j) {
        if (R[j].parent == i) {
            c.push_back(static_cast<int64_t>(j));
        }
    }
    return c;
}

/// The signals of the paths below branch i, the analyzer a having analyzed the path up to it.
template <class S>
void aux_paths(const std::vector<ReachSet<S>> &R, int64_t i, ReachSetAnalyzer a,
               std::vector<KleeneSignals> &out) {
    if (i >= 0) {
        a.analyze_single(R[static_cast<std::size_t>(i)]);
    }
    const std::vector<int64_t> c = aux_children(R, i);
    if (c.empty()) {
        out.push_back(a.signals());
    }
    // every child from its own copy (CORA analyzes the first child twice, see cora-differences)
    for (const int64_t j : c) {
        aux_paths(R, j, a, out);
    }
}

/// Raises for a parent that is no earlier branch (a cycle could not end).
template <class S>
void aux_check_inputs(const std::vector<ReachSet<S>> &R) {
    for (std::size_t j = 0; j < R.size(); ++j) {
        if (!(R[j].parent >= -1 && R[j].parent < static_cast<int64_t>(j))) {
            CORA_FAIL(Error::wrong_value, "branch " + std::to_string(j) + " has the parent " +
                                              std::to_string(R[j].parent) +
                                              "; a parent must be an earlier branch or -1");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <class S>
std::vector<KleeneSignals> ReachSetAnalyzer::analyze(const std::vector<ReachSet<S>> &R) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(R);
    }

    // 1. the paths from the roots, each from a copy of this analyzer
    std::vector<KleeneSignals> out;
    aux_paths(R, -1, *this, out);
    // 2. the signals of the paths
    return out;
}

template std::vector<KleeneSignals>
ReachSetAnalyzer::analyze(const std::vector<ReachSet<Zonotope>> &) const;
template std::vector<KleeneSignals>
ReachSetAnalyzer::analyze(const std::vector<ReachSet<PolyZonotope>> &) const;
template std::vector<KleeneSignals>
ReachSetAnalyzer::analyze(const std::vector<ReachSet<Set>> &) const;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
