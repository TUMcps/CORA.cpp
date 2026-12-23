// priv_one_param - the proven steps of a linear parametric system
//
// A matrix zonotope with one generator and constant parameters: e^{A dt} is one matrix zonotope in
// the same parameter (Althoff and Dolan, ACC 2012), so the entries of A stay dependent. The first
// window is linComb(X0, e^{A dt} X0) + F X0 plus the input solution, every later one is e^{A dt}
// applied to the one before plus the input solution of a step, reduced to zonotope_order. A step of
// this kind carries the sets and their interval part apart. Parameters that vary in time, of any
// number of generators, take the same steps with a transition of their own.
//
// Syntax:
//           bool one = priv_one_param_applies(sys, alg);
//           LinParamStep R = priv_one_param_first(sys, R0, U, u_trans, alg);
//           LinParamStep R = priv_one_param_next(R, alg);
//
// See also: init_reach, post, priv_one_param.cpp, priv_one_param_points.cpp
//
// References:
//    [1] M. Althoff and J. M. Dolan. "Reachability Computation of Low-Order Models for the Safety
//        Verification of High-Order Road Vehicle Models", ACC 2012.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/initReach.m
// CORA: contDynamics/@linParamSys/post.m
// CORALean: ContDynamics/LinParamSys/Operations/ReachZonoFloat.lean
// CORALean: ContDynamics/LinParamSys/Operations/ReachZonoVaryingFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/algorithms/lin_param_standard.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"

namespace cora::dynamics {

/// A zonotope c (n), G (h, n) with the box [lo, hi] (n) that it holds apart from its generators.
struct LinParamBoxed {
    /// The center.
    Tensor c;
    /// The generators, one per row.
    Tensor G;
    /// The lower bound of the error box.
    Tensor lo;
    /// The upper bound of the error box.
    Tensor hi;
};

/// What the steps of one size are made of: e^{A dt} with its remainder box and the input solution.
struct LinParamOneMaps {
    /// e^{A dt}: center (n, n), generators (eta, n, n) and the remainder box [lo, hi] (n, n).
    Tensor c, G, lo, hi;
    /// The input solution of a step, reduced; its box is zero.
    LinParamBoxed input;
    /// The Taylor order of the step.
    int order = 0;
};

/// The time-interval set of a window whose box is not zero, as the next step maps it.
struct LinParamOneWindow {
    /// The set of the window with its box apart.
    LinParamBoxed set;
};

/// Whether the steps of the system are those of one constant parameter (or of varying ones): not
/// for one constant parameter whose step size the proven step refuses, which is warned about.
bool priv_one_param_applies(const LinParamSys &sys, const alg::LinParamStandard &alg);

/// The first step from R_init for the inputs U plus the constant u_trans.
LinParamStep priv_one_param_first(const LinParamSys &sys, const sets::Zonotope &R_init,
                                  const sets::Zonotope &U, const Tensor &u_trans,
                                  const alg::LinParamStandard &alg);

/// The step after R.
LinParamStep priv_one_param_next(const LinParamStep &R, const alg::LinParamStandard &alg);

/// e^{A dt} of the boxed set X plus the input solution of a step, reduced to order: the step of a
/// window and of the set at its end. The box of the result is zero.
sets::Zonotope priv_one_param_map(const LinParamOneMaps &m, const LinParamBoxed &X, int order);

/// The set at the end of the first step (of X0) or of a later one (of the set before), reduced.
sets::Zonotope priv_one_param_point(const LinParamOneMaps &m, const sets::Zonotope &X, int order);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
