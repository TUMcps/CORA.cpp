// online_analyzer_node - a node of the formula graph of an online analyzer of reachable sets
//
// A node stands for a subformula of a desugared formula (Lercher and Althoff [1], Sec. 5): a
// constant, an atomic proposition (a leaf), a negation, a conjunction, a disjunction or an until
// with its window. It holds the four-valued satisfaction signal of its subformula, the indices of
// its parents and children in the graph of the analyzer, and for each parent the time interval up
// to which the parent has taken its signal (prop). A leaf of a proposition also collects tentative
// observations. Times propagated to all parents are dropped from the signal (made inconclusive)
// unless drop_propagated is off. The root has the pseudo-parent -1, which never takes anything.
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
//           ap - the proposition of an ap node (required there, refused elsewhere)
//           interval - the window of an until node (required there, refused elsewhere)
//
// Outputs:
//           n - the node, no children, nothing propagated, its signal inconclusive (true or false
//             for a constant)
//
// See also: online_reach_set_analyzer.h, four_valued.h, tentative_kleene_signal.h
//
// References:
//    [1] F. Lercher and M. Althoff. "Using Four-Valued Signal Temporal Logic for Incremental
//        Verification of Hybrid Systems", CAV 2024.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineAnalyzerNode.m
// CORALean: Specification/OnlineAnalyzerNode/OnlineAnalyzerNode.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/set.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/tentative_kleene_signal.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::specification {

/// The operator of a node of the formula graph.
enum class OnlineNodeType {
    true_,  ///< the constant true
    false_, ///< the constant false
    ap,     ///< an atomic proposition
    not_,   ///< a negation
    and_,   ///< a conjunction
    or_,    ///< a disjunction
    until,  ///< an until with its window
};

/// A subformula of the graph of an online analyzer, with its four-valued satisfaction signal.
class OnlineAnalyzerNode {
  public:
    // Construction --------------------------------------------------------------------------------

    /// The node of the given type; an ap node needs ap and an until node interval, other nodes
    /// take neither (Error::wrong_input_in_constructor).
    OnlineAnalyzerNode(OnlineNodeType type, int64_t idx, std::vector<int64_t> parents,
                       bool drop_propagated = true,
                       std::optional<AtomicProposition> ap = std::nullopt,
                       std::optional<StlInterval> interval = std::nullopt);


    // Basic ---------------------------------------------------------------------------------------

    /// The operator of the node.
    OnlineNodeType type() const noexcept { return type_; }

    /// The index of the node in the graph.
    int64_t idx() const noexcept { return idx_; }

    /// The indices of the parents (-1 for the pseudo-parent of the root).
    const std::vector<int64_t> &parents() const noexcept { return parents_; }

    /// The indices of the children, in the order of the operands.
    const std::vector<int64_t> &children() const noexcept { return children_; }

    /// The satisfaction signal of the subformula.
    const FourValuedSignal &signal() const noexcept { return signal_; }

    /// For each parent, the interval up to which it has taken the signal (empty: nothing yet).
    const std::vector<StlInterval> &prop() const noexcept { return prop_; }

    /// Whether times propagated to all parents are dropped from the signal.
    bool drop_propagated() const noexcept { return drop_propagated_; }

    /// The proposition of an ap node.
    const std::optional<AtomicProposition> &ap() const noexcept { return ap_; }

    /// The window of an until node.
    const std::optional<StlInterval> &interval() const noexcept { return interval_; }

    /// The tentative observations of an ap node.
    const TentativeKleeneSignal &tentative() const noexcept { return tentative_; }


    // Operations ----------------------------------------------------------------------------------

    /// Registers the child of index child.
    void add_child(int64_t child);

    /// Registers the parent of index parent, nothing propagated to it yet.
    void add_parent(int64_t parent);

    /// Observes the set S in location loc over the interval I: final, or kept for later if
    /// tentative. Only for a leaf; an interval before a propagated time is refused.
    void observe_set(const sets::Set &S, const StlInterval &I, int64_t loc, bool tentative);

    /// The signal updated from the signals of the children, in their order, the tentative
    /// observations in make_valid made final; the conclusive interval for the children, none for a
    /// leaf.
    std::optional<StlInterval> propagate(const std::vector<FourValuedSignal> &children,
                                         const StlInterval &make_valid);

    /// Records that parent has taken the signal up to I; I must not shrink. Drops the times that
    /// all parents have taken.
    void set_propagated(int64_t parent, const StlInterval &I);

    /// The label of the node: its operator, with its window for an until.
    std::string to_string() const;

  private:
    OnlineNodeType type_;
    int64_t idx_;
    std::vector<int64_t> parents_;
    std::vector<int64_t> children_;
    std::vector<StlInterval> prop_;
    bool drop_propagated_;
    FourValuedSignal signal_;
    std::optional<AtomicProposition> ap_;
    std::optional<StlInterval> interval_;
    TentativeKleeneSignal tentative_;
};

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
