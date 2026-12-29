// priv - the private functions of nonlin_das_sys, as CORA's @nonlinDASys/linReach and helpers
//
// Not for callers of the class: init_reach and post use them. A step linearizes the system,
// eliminates the algebraic variables, solves the affine system, and enlarges the linearization
// error until it holds.
//
// Syntax:
//           DaeStep s = priv_dae_reach_step(sys, R, y0, relation, error_x, error_y, U, u_trans,
//           alg);
//
// See also: priv_dae_reach.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   16-December-2026
// Reviewed:      ---

// CORA.cpp only: the declarations of the private functions of nonlin_das_sys.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

/// (f, g) as one system over (x, y) and u, derived on the first call.
const NonlinearSys &priv_dae_stacked(const NonlinDASys &sys);

/// The point and the matrices a step linearizes with, plain doubles that need no certificate:
/// x*, y*, M ~ C F^-1 (n, p), N ~ F^-1 (p, p), S ~ F^-1 D (p, n), row by row, and u*.
struct DaePoint {
    std::vector<double> xs, ys, M, N, S, us;
};

/// The point of the step from R, y0 the guess of y at the center of R: that of
/// NonlinDASys::linearize.
DaePoint priv_dae_point(const NonlinDASys &sys, const sets::Zonotope &R, const Tensor &y0,
                        const std::optional<sets::Zonotope> &U, const Tensor &u_trans,
                        double time_step);

/// The relation of y at the start, about the point: the box of w that Krawczyk's operator maps
/// strictly into itself over the box of R, which holds one y for every x in R.
DaeRelation priv_dae_start(const NonlinDASys &sys, const DaePoint &P, const sets::Zonotope &R,
                           const std::optional<sets::Zonotope> &U, const Tensor &u_trans);

/// One step from R with the relation of y at the start and the bounds of the step before
/// (CORALean's linReachLoopFloat of NonlinDASys), both sets reduced to the zonotope order.
DaeStep priv_dae_step(const NonlinDASys &sys, const DaePoint &P, const sets::Zonotope &R,
                      const DaeRelation &rel, const Tensor &error_x, const Tensor &error_y,
                      const std::optional<sets::Zonotope> &U, const Tensor &u_trans,
                      const alg::DaeLinearization &alg);

/// y* - S (R - x*) + W, the algebraic variables of the states in R under the relation.
sets::Zonotope priv_dae_algebraic(const DaeRelation &rel, const sets::Zonotope &R);

/// The step from R: its point, the relation (that of the step before, or priv_dae_start) and
/// priv_dae_step. An error beyond max_error_x or max_error_y and sets with NaN or infinite
/// entries raise.
DaeStep priv_dae_reach_step(const NonlinDASys &sys, const sets::Zonotope &R, const Tensor &y0,
                            const DaeRelation *relation, const Tensor &error_x,
                            const Tensor &error_y, const std::optional<sets::Zonotope> &U,
                            const Tensor &u_trans, const alg::DaeLinearization &alg);

/// A pass of the adaptive algorithm: the set, the guess of y, the relation (none before the first
/// step) and the errors that it starts from, its step size and its step.
struct DaePassRecord {
    sets::Zonotope R;
    Tensor y;
    std::optional<DaeRelation> relation;
    Tensor error_x, error_y;
    double time_step = 0;
    DaeStep step;
};

/// Where this thread records its passes, for the tests; none by default.
std::vector<DaePassRecord> *&priv_dae_pass_record();

/// The constant input of step k (0-based): none, the one given, or the row of step k (the last
/// row if one row serves all steps).
inline Tensor priv_dae_input(const ReachProblem<> &problem, const Tensor &like, int64_t m, int k) {
    if (!problem.input) {
        return like.zeros_like({m});
    }
    if (problem.input->ndim() == 1) {
        return *problem.input;
    }
    const int64_t steps = problem.input->shape()[0];
    if (k >= steps && steps != 1) {
        CORA_FAIL(Error::dimension_mismatch, "input has " + std::to_string(steps) +
                                                 " rows, one per step, and step " +
                                                 std::to_string(k + 1) + " has none");
    }
    return problem.input->slice(-2, steps == 1 ? 0 : k, steps == 1 ? 1 : k + 1).squeeze(-2);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
