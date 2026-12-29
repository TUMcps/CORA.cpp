// priv_falsify_mix_int - falsification of a hybrid automaton through its mixed-integer encoding
//
// Syntax:
//           FalsifyResult r = priv_falsify_mix_int(HA, problem, specs, options, start, model);
//
// Inputs:
//           HA - a hybrid automaton with linear dynamics and linear resets
//           problem - the sets, the horizon and the nominal input
//           specs - the specifications on the states
//           options - max_time, n_const_inp (the steps of the encoding)
//           start - the location of the initial state
//           model - the run of the unknowns of N steps and its simulation
//
// Outputs:
//           r - whether a violation was found, the run of the least robustness
//
// See also: falsify, dynamics_encoding_milp

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@hybridAutomaton/falsify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#pragma once

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/linear_sys/falsify.h"
#include "dynamics/linear_sys/falsify/private/priv_falsify.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace cora::dynamics {

/// Falsification on the encodings of 5, 10, 20, ... steps (or n_const_inp): a candidate is a run
/// whose jumps fall on the steps, counted by the simulation of model(N).
FalsifyResult priv_falsify_mix_int(const HybridAutomaton &HA, const FalsifyProblem &problem,
                                   const std::vector<FalsifySpec> &specs,
                                   const FalsifyOptions &options, int64_t start,
                                   const std::function<FalsifyModel(int64_t)> &model);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
