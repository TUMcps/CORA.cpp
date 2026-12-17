// reach_set_analyzer - the Kleene signals of atomic propositions on a reachable set
//
// For every atomic proposition the analyzer collects where it can be true and where it can be
// false (FiniteKleeneSignalBuilder): a set over a time interval that intersects the proposition
// makes it possibly true there, one that is not inside it possibly false. A proposition with a
// mask (Stl::masks) is only marked on intervals where its mask is true somewhere. The Kleene
// signals of the propositions are then true where only true is possible, false where only false
// is, else unknown. A reachable set of a hybrid automaton is a tree of branches (ReachSet::parent);
// analyze gives the signals of every root-to-leaf path. The analyzer is a value; analyze does not
// change it.
//
// Syntax:
//           ReachSetAnalyzer a(aps, dur);
//           ReachSetAnalyzer a(aps, dur, masks);
//
// Inputs:
//           aps - the atomic propositions by name
//           dur - the duration of the signals, non-negative
//           masks - the times at which each proposition matters; optional, default: all times
//
// Outputs:
//           a - the analyzer, nothing marked yet
//
// See also: stl.h, atomic_proposition.h, finite_kleene_signal_builder.h, trajectory_analyzer.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/reachSetAnalyzer.m
// CORALean: Specification/ReachSetAnalyzer/ReachSetAnalyzer.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/sets/set.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_kleene_signal_builder.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl_interval.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cora::specification {

/// The Kleene signal of each proposition, by name.
using KleeneSignals = std::map<std::string, FiniteSignal<Kleene>>;

/// Collects where atomic propositions can be true or false on reachable sets.
class ReachSetAnalyzer {
  public:
    // Construction --------------------------------------------------------------------------------

    /// The analyzer of the propositions aps over [0, dur], each marked only where its mask is true
    /// (no mask: everywhere); Error::wrong_input_in_constructor for dur < 0.
    ReachSetAnalyzer(std::map<std::string, AtomicProposition> aps, double dur,
                     std::map<std::string, FiniteSignal<bool>> masks = {});


    // Basic ---------------------------------------------------------------------------------------

    /// The atomic propositions by name.
    const std::map<std::string, AtomicProposition> &aps() const noexcept { return aps_; }

    /// The masks by name.
    const std::map<std::string, FiniteSignal<bool>> &masks() const noexcept { return masks_; }


    // Operations ----------------------------------------------------------------------------------

    /// The signals of every root-to-leaf path of the branches R (ReachSet::parent, -1 for a root),
    /// each analyzed from a copy of this analyzer.
    template <class S>
    std::vector<KleeneSignals> analyze(const std::vector<dynamics::ReachSet<S>> &R) const;

    /// Marks the propositions on every set over a step of R, in the location of R.
    template <class S>
    void analyze_single(const dynamics::ReachSet<S> &R);

    /// Marks the propositions on the set S in location loc over the time interval I.
    void analyze_time_interval(const sets::Set &S, int64_t loc, const StlInterval &I);

    /// The Kleene signal of each proposition from what is marked.
    KleeneSignals signals() const;

  private:
    std::map<std::string, AtomicProposition> aps_;
    std::map<std::string, FiniteKleeneSignalBuilder> builders_;
    std::map<std::string, FiniteSignal<bool>> masks_;
};

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
