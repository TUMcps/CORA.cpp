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
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"

#include <optional>

namespace cora::dynamics {

/// One step of the inner approximation: the polytope at its end and the error bound of the step
/// (n, 1).
struct InnerStep {
    sets::Polytope time_point;
    Tensor error;
};

/// One step from R: the Minkowski difference of the solution of the
/// linearized system and of the linearization error; `error` is that of the step before (n, 1).
/// None if the box around R is empty.
std::optional<InnerStep> priv_lin_reach_inner(const NonlinearSys &sys, const sets::Polytope &R,
                                              const Tensor &error,
                                              const std::optional<sets::Zonotope> &U,
                                              const alg::InnerMinkdiff &alg);

/// How far a step of the inner approximation is from its linearization.
struct InnerError {
    Tensor A;             ///< the Jacobian at x*
    Vec xs;               ///< the expansion point x*
    sets::Zonotope error; ///< all x(dt) - e^{A dt} (x(0) - x*)
    Tensor bound;         ///< the bound (n, 1) of the linearization error, for the next step
};

/// The error of the step from the box X under the constant input u (m), `error` that of the step
/// before (n, 1): the remainder over a set of all runs of the step is the input of one linear step
/// from x* alone, which holds what a run adds to the linear image.
InnerError priv_inner_error(const NonlinearSys &sys, const sets::Interval &X, const Tensor &error,
                            const std::optional<Tensor> &u, double time_step);

/// The polytope at the end of a step and what it is made of.
struct InnerCut {
    Vec normal;  ///< the normals, row by row
    Vec offset0; ///< the offsets less the error of the step
    Vec offset;  ///< the offsets less the rounding of the normals too
    Vec center;  ///< the center of the error
    Vec radius;  ///< its radius
};

/// What the cut takes, k halfspaces and n states.
struct InnerCutData {
    Tensor A, M, K;       ///< the Jacobian, a computed e^{A dt} and an inverse of it, (n, n) each
    double time_step;     ///< the step size
    Vec C, d;             ///< the start polytope C x <= d, C row by row
    Box X;                ///< its box
    Vec xs;               ///< the expansion point
    sets::Zonotope error; ///< the error of the step
};

/// The Minkowski difference of a step without the offsets `offset`; empty if e^{A dt} has no
/// enclosure.
std::optional<InnerCut> priv_inner_cut(const InnerCutData &data);

/// Sets cut.offset by the box Y of the polytope cut.normal y <= cut.offset0; false if K is far from
/// the inverse of M.
bool priv_inner_correct(const InnerCutData &data, const Box &Y, InnerCut &cut);

/// The step at tensor order 2, whose states are proven to be reached from R.
struct InnerParts {
    InnerCutData data; ///< what the cut takes
    InnerCut cut;      ///< the polytope at the end of the step
    sets::Interval Y;  ///< the box of the polytope cut.normal y <= cut.offset0
    Tensor bound;      ///< the bound (n, 1) of the linearization error, for the next step
};

/// The parts of the step from R, whose proven box is `box`; the arguments of
/// priv_lin_reach_inner.
InnerParts priv_inner_parts(const NonlinearSys &sys, const sets::Polytope &R,
                            const sets::Interval &box, const Tensor &error,
                            const std::optional<sets::Zonotope> &U, double dt);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
