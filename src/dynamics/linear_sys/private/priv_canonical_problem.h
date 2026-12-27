// priv_canonical_problem - a problem of a linear system with all terms as one of x' = A x + B u
//
//           x' = A x + B' u',   y = C x + v'
//           B' = [B E c],   u' in U x W x {1},   v' in D U + k + F V
//
// The one place where the terms c, D, k, E and F enter: every algorithm runs on the canonical
// system. The input u' only collects the inputs, the disturbance and the offset, without a rounded
// operation, so a trajectory of the one system is a trajectory of the other and a theorem on A, B'
// and U' covers the run. The offset is the center of an input, which costs no tightness, and a
// sparse A stays sparse (canonical_form, the form with B = I, has n columns instead).
//
// Syntax:
//           priv_check_uncertain_sets(sys, W, V);
//           canonical = priv_canonical_problem(sys, problem);
//           canonical = priv_canonical_problem(sys, backward_problem);
//           canonical = priv_canonical_problem(sys, simulation_problem);
//           in = priv_collect_inputs(sys, U, W);
//           priv_require_no_disturbance(sys);
//           priv_require_canonical(sys);
//
// Inputs:
//           sys - a linear system
//           problem - a problem of reach, verify or simulate_random
//           backward_problem - a problem of reach_backward
//           simulation_problem - a problem of simulate
//           U - the input set; none: no input
//           W - the disturbance set; none: no disturbance
//           V - the noise set; none: no noise
//
// Outputs:
//           canonical - the canonical system and problem; none if the system has no other term than
//             B and C, or none that the problem reads
//           in - B' and U'; none if neither c nor E enters
//
// See also: LinearSys::reach, LinearSys::verify, LinearSys::canonical_form

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: canonicalForm.m maps the inputs to the state space instead, with rounding

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/backward_problem.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"

#include <optional>

namespace cora::dynamics {

/// A linear system x' = A x + B u, y = C x + v and its problem; v in the noise set, F the identity.
template <class Problem>
struct CanonicalProblem {
    LinearSys sys;   ///< the system
    Problem problem; ///< the problem
};

/// The inputs of the state in one: B' = [B E c] and U' = U x W x {1}.
struct CollectedInputs {
    Tensor B;         ///< the matrix B'
    sets::Zonotope U; ///< the set U'
};

/// Raises if W does not fit E or V does not fit F: a set without its matrix would be ignored.
void priv_check_uncertain_sets(const LinearSys &sys, const std::optional<sets::Zonotope> &W,
                               const std::optional<sets::Zonotope> &V);

/// B' and U'; none if c is zero and there is no disturbance. Without U the columns of B are left
/// out.
std::optional<CollectedInputs> priv_collect_inputs(const LinearSys &sys,
                                                   const std::optional<sets::Zonotope> &U,
                                                   const std::optional<sets::Zonotope> &W);

/// D U + k + F V; none if it is zero.
std::optional<sets::Zonotope> priv_output_inputs(const LinearSys &sys,
                                                 const std::optional<sets::Zonotope> &U,
                                                 const std::optional<sets::Zonotope> &V);

/// The canonical system and problem; none for a system of A, B and C, whose problem stays the same.
template <class S>
std::optional<CanonicalProblem<ReachProblem<S>>>
priv_canonical_problem(const LinearSys &sys, const ReachProblem<S> &problem);

/// The same of a backward problem: the offset joins the input, the disturbance is mapped by E.
std::optional<CanonicalProblem<BackwardProblem>>
priv_canonical_problem(const LinearSys &sys, const BackwardProblem &problem);

/// The same of a simulation: w and the offset join the input, a row per run if one of them has it.
/// The outputs are not part of it.
std::optional<CanonicalProblem<SimulationProblem>>
priv_canonical_problem(const LinearSys &sys, const SimulationProblem &problem);

/// Raises if a step operation, whose arguments hold no disturbance set, is called on a system with
/// one.
void priv_require_no_disturbance(const LinearSys &sys);

/// Raises if an algorithm that reads A and B alone is started on a system with c or E.
void priv_require_canonical(const LinearSys &sys);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
