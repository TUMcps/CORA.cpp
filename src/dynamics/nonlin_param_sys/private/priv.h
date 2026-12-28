// priv - the private functions of nonlin_param_sys: the parameters as inputs, the step
//
// Not for callers of the class: the constructors, reach, init_reach, post and output_set use them.
//
// Syntax:
//           InputVectorField h = priv_joint(f, m);
//           Interval Pk = priv_parameters_of_step(P, k);
//           ParamStep S = priv_param_step(sys, R, error, U, P, alg);
//           priv_check_parameter_set(P, q, per_step);
//           priv_check_step(sys, R, U, P, alg);
//
// Inputs:
//           f - the dynamics f(x, u, p)
//           m - the number of inputs u
//           P - the parameters, one interval (q) or one per step (K, q)
//           k - the number of the step
//           sys - the system
//           R - the set at the start of the step
//           error - the linearization error of the step before
//           U - the input set
//           alg - the options of the step
//           q - the number of parameters
//           per_step - whether one interval per step is allowed
//
// Outputs:
//           h - the field f(x, (u, p))
//           Pk - the parameters of step k
//           S - the step
//
// See also: cora/dynamics/nonlin_param_sys/nonlin_param_sys.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the declarations of the private functions of nonlin_param_sys

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_param_sys/algorithms/param_linearization.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>

namespace cora::dynamics {

/// The field f(x, (u, p)): the parameters behind the m inputs.
InputVectorField priv_joint(const ParamVectorField &f, int64_t m);

/// The parameters of step k: the interval (q), or row k of one interval per step (K, q).
sets::Interval priv_parameters_of_step(const sets::Interval &P, int64_t k);

/// One step of alg::ParamLinearization from R, whose linearization error was `error` in the step
/// before; the sets are not reduced below the order of the algorithm.
ParamStep priv_param_step(const NonlinParamSys &sys, const sets::Zonotope &R, const Tensor &error,
                          const std::optional<sets::Zonotope> &U, const sets::Interval &P,
                          const alg::ParamLinearization &alg);

/// Raises unless the options, the sets and the parameters of a step fit the system.
void priv_check_step(const NonlinParamSys &sys, const sets::Zonotope &R,
                     const std::optional<sets::Zonotope> &U, const sets::Interval &P,
                     const alg::ParamLinearization &alg);

/// Raises unless P is a bounded interval of the q parameters (or, if per_step, one per step).
void priv_check_parameter_set(const std::optional<sets::Interval> &P, int64_t q, bool per_step);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
