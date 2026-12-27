// priv - the private functions of lin_prob_sys: the step of reach and its checks
//
// Syntax:
//           ProbStep S = priv_prob_step(sys, R, U, alg);
//           priv_check_step(sys, R, U, alg);
//
// Inputs:
//           sys - a linear system driven by white noise
//           R - the laws at the start of the step
//           U - the input set, or none for the input 0
//           alg - the options
//
// Outputs:
//           S - the laws over the step and at its end
//
// See also: cora/dynamics/lin_prob_sys/lin_prob_sys.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the declarations of the private functions of lin_prob_sys

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_prob_sys/algorithms/prob_standard.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <optional>

namespace cora::dynamics {

/// One step of alg::ProbStandard from the laws R.
ProbStep priv_prob_step(const LinProbSys &sys, const sets::ProbZonotope &R,
                        const std::optional<sets::Zonotope> &U, const alg::ProbStandard &alg);

/// Raises unless the options and the sets of a step fit the system.
void priv_check_step(const LinProbSys &sys, const sets::ProbZonotope &R,
                     const std::optional<sets::Zonotope> &U, const alg::ProbStandard &alg);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
