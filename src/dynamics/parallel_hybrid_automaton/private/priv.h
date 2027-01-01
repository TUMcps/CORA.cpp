// priv - the private functions of parallel_hybrid_automaton
//
// The labels of the transitions of the components and where they occur, the transitions that
// jump together on a label, and the outputs of the components on the joint state.
//
// Syntax:
//           occ = priv_label_occurrences(PHA);
//           sets = priv_gather_transitions(PHA, locations, label, occ);
//           C = priv_outputs(PHA, locations);
//           at = priv_location_at(PHA, cache);
//           priv_check_tuple(PHA, locations);
//
// See also: ParallelHybridAutomaton::merge_transition_sets

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the declarations of the private functions of parallel_hybrid_automaton.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/hybrid_automaton/private/priv.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

/// Per label, the components whose automaton has a transition with that label (sorted, unique).
using LabelOccurrences = std::map<std::string, std::vector<int64_t>>;

/// Where every label of the transitions of the components occurs.
LabelOccurrences priv_label_occurrences(const ParallelHybridAutomaton &PHA);

/// The participants of a jump on `label` in the location tuple: per component that knows the label,
/// the transitions of its location with that label; empty if one of them has none (no jump).
std::vector<std::vector<const Transition *>>
priv_gather_transitions(const ParallelHybridAutomaton &PHA, const std::vector<int64_t> &locations,
                        const std::string &label, const LabelOccurrences &occurrences);

/// The joint jump of the instant transitions without label (guard: the whole space) of the
/// components in the location tuple, the first of each, if two or more have one: they jump
/// together, from the states before any of them; else none.
std::optional<Transition> priv_instant_transition(const ParallelHybridAutomaton &PHA,
                                                  const std::vector<int64_t> &locations);

/// The outputs of the components in the location tuple on the joint state: C (p_k, N) of a linear
/// flow with an output matrix, else the states of the component; 0 where the location has an
/// output g(x, u) of its own (priv_output_exprs has it).
std::vector<Tensor> priv_outputs(const ParallelHybridAutomaton &PHA,
                                 const std::vector<int64_t> &locations);

/// The same outputs as expressions of the joint state (the variables 0..N-1) and, where a location
/// has an output g(x, u), of the global inputs (from N on). An output that depends on itself
/// through the inputs is refused.
std::vector<std::vector<tensor::Expr>> priv_output_exprs(const ParallelHybridAutomaton &PHA,
                                                         const std::vector<int64_t> &locations,
                                                         const std::vector<Tensor> &outputs);

/// Whether the location of component k in the tuple has an output g(x, u) of its own.
bool priv_has_output(const ParallelHybridAutomaton &PHA, const std::vector<int64_t> &locations,
                     std::size_t k);

/// The location products built so far, by location index.
using ProductCache = std::map<int64_t, Location>;

/// The location of an index: its product, built on the first request and kept in cache.
LocationAt priv_location_at(const ParallelHybridAutomaton &PHA, ProductCache &cache);

/// Raises Error::wrong_value if the tuple does not name a location of each component.
void priv_check_tuple(const ParallelHybridAutomaton &PHA, const std::vector<int64_t> &locations);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
