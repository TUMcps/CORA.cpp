// priv - the private functions of nonlinear_sys_dt, as CORA's linReach and its private helpers
//
// Not for callers of the class: post and reach use them.
//
// Syntax:
//           auto [X, error] = priv_lin_reach(sys, R, U, alg);
//
// See also: nonlinear_sys_dt.h, reach.cpp

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the declarations of the private functions of nonlinear_sys_dt.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys/private/priv.h"
#include "cora/cont_dynamics/algorithms/discrete_linearization.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <optional>
#include <utility>

namespace cora::dynamics {

/// The set of the inputs of a system: U, or the zero input if none is given; none without inputs.
std::optional<sets::Zonotope> priv_input_set(const NonlinearSysDT &sys, const Tensor &like,
                                             const std::optional<sets::Zonotope> &U);

/// One step from R (CORA's linReach): linearized at the center of R and of U, plus the error of
/// the tensor order, reduced to zonotope_order; the set and the error.
std::pair<sets::Zonotope, sets::Zonotope> priv_lin_reach(const NonlinearSysDT &sys,
                                                         const sets::Zonotope &R,
                                                         const std::optional<sets::Zonotope> &U,
                                                         const alg::DiscreteLinearization &alg);

/// The linearization error of the step map over Rdelta (relative to the center of R) and the
/// centered input set U0 (CORA's priv_linError_mixed_noInt, tensor order 2, and
/// priv_linError_thirdOrder, tensor order 3), reduced to zonotope_order; p_x, p_u the point.
sets::Zonotope priv_lin_error(const NonlinearSys &f, const sets::Zonotope &Rdelta,
                              const std::optional<sets::Zonotope> &U0, const Tensor &p_x,
                              const Tensor &p_u, const alg::DiscreteLinearization &alg);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
