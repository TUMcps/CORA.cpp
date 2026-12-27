// priv_dependent - a step whose constant input shares the parameters of the matrix
//
//           x' = A(p) x + u(p) + v(t), A(p) = C + sum_i p_i G_i, u(p) = c + sum_i p_i g_i, p in
//           [-1, 1]^h
//
// The constant input is one more state: z = (x, 1) has z' = [A(p) u(p); 0 0] z + (v, 0), a system
// whose matrix alone holds the parameters. The series of its exponential then keeps the products of
// the parameters of the matrix and of the input, and the curvature covers the whole input.
//
// Syntax:
//           DependentStepper step(A, u, type, r, eta, terms);
//           auto [R_ti, R_tp] = step.homogeneous(R);
//           Zonotope S = step.input(V);
//
// Inputs:
//           A - the matrix zonotope of the system matrices (n, n), h generators
//           u - the constant input, a zonotope (n) whose generator i has the parameter p_i
//           type - whether the parameters are constant or vary in time
//           r - the step size
//           eta - the order of the Taylor series
//           terms - the orders of the series kept as a matrix zonotope
//           R - the set at the start of the step, a zonotope (n)
//           V - the set of v(t), a zonotope (n)
//
// Outputs:
//           R_ti - the states over the step without v
//           R_tp - the states at its end without v
//           S - what v adds, over the step and at its end
//
// See also: init_reach_input_dependence

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA writes the products of the parameters out up to the second order

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/lin_param_sys/private/priv.h"

#include <cstdint>
#include <utility>

namespace cora::dynamics {

/// The step of size r of a system whose constant input shares the parameters of its matrix.
class DependentStepper {
  public:
    /// The series of the extended system.
    DependentStepper(const sets::Zonotope &A, const sets::Zonotope &u, ParamType type, double r,
                     int eta, int terms);

    /// The states over the step from R and at its end, without v.
    std::pair<sets::Zonotope, sets::Zonotope> homogeneous(const sets::Zonotope &R) const;

    /// What every v(t) in V adds, over the step and at its end.
    sets::Zonotope input(const sets::Zonotope &V) const;

  private:
    int64_t n_;             ///< the number of states of the system
    double r_;              ///< the step size
    LinParamSeries series_; ///< the series of the extended system
    sets::Interval F_;      ///< its curvature
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
