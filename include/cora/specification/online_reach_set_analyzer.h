// online_reach_set_analyzer - the incremental verdict of a formula on reachable sets as they come
//
// The desugared formula becomes a graph of nodes (OnlineAnalyzerNode), equal subformulas shared,
// node 0 the root (Lercher and Althoff [1], Sec. 5). Each observed set updates the leaves: its
// atomic propositions, and the comparisons as propositions of their sets (Stl::convert2set). Every
// propagation_frequency observations the signals flow up the graph, children before parents, and
// times that all parents have taken are dropped. The verdict is the four-valued signal of the root
// at time 0: inconclusive until the observations decide it. Observations must come in time order;
// a tentative one (with make_valid) becomes final only on make_valid at the next propagation. The
// analyzer owns its nodes; edges are indices into nodes().
//
// Syntax:
//           OnlineReachSetAnalyzer a(phi);
//           OnlineReachSetAnalyzer a(phi, propagation_frequency);
//           OnlineReachSetAnalyzer a(phi, propagation_frequency, drop_propagated);
//
// Inputs:
//           phi - a formula over comparisons and atomic propositions
//           propagation_frequency - the number of observations between propagations; 0 for
//             none but force_propagation; default: 1
//           drop_propagated - whether nodes drop the times their parents took; default: true
//
// Outputs:
//           a - the analyzer, nothing observed
//
// See also: online_analyzer_node.h, reach_set_analyzer.h, model_check_reach_set
//
// References:
//    [1] F. Lercher and M. Althoff. "Using Four-Valued Signal Temporal Logic for Incremental
//        Verification of Hybrid Systems", CAV 2024.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineReachSetAnalyzer.m
// CORALean: Specification/OnlineReachSetAnalyzer/OnlineReachSetAnalyzer.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/set.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/online_analyzer_node.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::specification {

/// Decides a formula incrementally from reachable sets observed in time order.
class OnlineReachSetAnalyzer {
  public:
    // Construction --------------------------------------------------------------------------------

    /// The analyzer of phi, propagating every propagation_frequency observations (0: only on
    /// force_propagation); Error::wrong_input_in_constructor for a negative frequency.
    explicit OnlineReachSetAnalyzer(const Stl &phi, int64_t propagation_frequency = 1,
                                    bool drop_propagated = true);


    // Basic ---------------------------------------------------------------------------------------

    /// The nodes of the graph, the root first.
    const std::vector<OnlineAnalyzerNode> &nodes() const noexcept { return nodes_; }

    /// The indices of the leaves.
    const std::vector<int64_t> &leaves() const noexcept { return leaves_; }

    /// The number of observations between propagations.
    int64_t propagation_frequency() const noexcept { return propagation_frequency_; }

    /// The number of observations so far.
    int64_t num_observations() const noexcept { return num_observations_; }


    // Operations ----------------------------------------------------------------------------------

    /// Propagates now, every tentative observation made final.
    void force_propagation();

    /// The verdict: the signal of the root at time 0.
    FourValued get_verdict() const;

    /// Observes the set S in location loc over I (nothing for an empty I); tentatively if
    /// make_valid is given, which then says which times the next propagation makes final.
    void observe_set(const sets::Set &S, const StlInterval &I, int64_t loc = 0,
                     const std::optional<StlInterval> &make_valid = std::nullopt);

  private:
    std::vector<OnlineAnalyzerNode> nodes_;
    std::vector<int64_t> leaves_;
    int64_t propagation_frequency_;
    int64_t num_observations_ = 0;

    /// Propagates the observations up the graph, the tentative ones in make_valid made final.
    void propagate(const StlInterval &make_valid);
};

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
