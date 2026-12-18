// priv_inner - the declarations of the step of the inner approximation of a nonlinear system
//
// Not for callers of the class: the algorithm "inner_minkdiff" uses it.
//
// Syntax:
//           std::optional<InnerStep> s = priv_lin_reach_inner(sys, R, error, U, alg);
//
// See also: priv.h, inner_minkdiff.h

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the declarations of the private functions of nonlinear_sys.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/inner_minkdiff.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <optional>

namespace cora::dynamics {

/// One step of the inner approximation: the polytope at its end, the constrained zonotope over it
/// (none if one of its ends is empty) and the error bound of the step (n, 1).
struct InnerStep {
    sets::Polytope time_point;
    std::optional<sets::ConZonotope> time_interval;
    Tensor error;
};

/// One step from R: the Minkowski difference of the solution of the
/// linearized system and of the linearization error; `error` is that of the step before (n, 1).
/// None if the box around R is empty.
std::optional<InnerStep> priv_lin_reach_inner(const NonlinearSys &sys, const sets::Polytope &R,
                                              const Tensor &error,
                                              const std::optional<sets::Zonotope> &U,
                                              const alg::InnerMinkdiff &alg);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
