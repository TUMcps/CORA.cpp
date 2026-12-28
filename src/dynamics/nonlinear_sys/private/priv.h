// priv - the private functions of nonlinear_sys, as CORA's linReach and its private helpers
//
// Not for callers of the class: init_reach and post use them. A step linearizes the system,
// solves the affine system, and enlarges the linearization error until it holds.
//
// Syntax:
//           NonlinearStep s = priv_lin_reach(sys, R, error, U, alg);
//
// See also: nonlinear_sys.h, reach.cpp, linearize.cpp

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       09-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the declarations of the private functions of nonlinear_sys.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_block.h"
#include "dynamics/linear_sys/private/priv_steps.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace cora::dynamics {
// The error of a step -----------------------------------------------------------------------------

/// The linearization error of a step (CORA's trueError and VerrorDyn): the bound per state (n, 1)
/// and the set of the error.
struct AbstractionError {
    Tensor bound;
    sets::Zonotope set;
};


// The affine step ---------------------------------------------------------------------------------

/// One step of the affine system x' = A x + u, with what the solutions of the error of the step
/// reuse: the powers of A and the block structure (the step of nonlinear and algebraic systems).
struct AffineStep {
    TaylorLinSys taylor;
    Blocks blocks;
    sets::Zonotope time_interval, time_point;
};

/// The step of sys from R_delta (relative to the expansion point) with the input set U and the
/// constant input u_const, in n = dim states (CORA's oneStep of linReach).
AffineStep priv_affine_step(const LinearSys &sys, const sets::Zonotope &R_delta,
                            const sets::Zonotope &U, const Tensor &u_const, double time_step,
                            int taylor_terms);

/// The exponential e^M that the tests give priv_affine_step's powers (none: Tensor::expm), as
/// TaylorLinSys::set_expm takes it: the lean backend has none.
void priv_affine_step_set_expm(std::function<Tensor(const Tensor &)> expm);

/// The input set U without its center (CORA's params.U after the split into U and uTrans); without
/// a set, the input 0; none for a system without inputs (m = 0). `like` gives the backend.
std::optional<sets::Zonotope> priv_centered_inputs(const Tensor &like, int64_t m,
                                                   const std::optional<sets::Zonotope> &U);

/// The failure of a linearization error that is NaN or beyond 1e100: the reachable set explodes.
void priv_check_exploded(const Tensor &error);


/// The step whose sets are returned: refused if one has NaN or infinite entries. The error of a
/// linear f is 0, so that only its sets show a step that is too large.
template <class Step>
Step priv_finite_step(Step step) {
    sets::priv_check_finite(step.time_interval);
    sets::priv_check_finite(step.time_point);
    return step;
}


// The errors and the steps ------------------------------------------------------------------------

/// One step from R whose linearization error was `error` in the step before (CORA's linReach
/// with alg "lin"): the sets over the step, at its end, and the error of this step.
NonlinearStep priv_lin_reach(const NonlinearSys &sys, const sets::Zonotope &R, const Tensor &error,
                             const std::optional<sets::Zonotope> &U, const alg::Linearization &alg);

/// The linearization error over R, a set relative to lin.x_star, with the centered input set U0
/// (CORA's priv_abstrerr_lin, tensorOrder 2 or 3).
AbstractionError priv_abstrerr_lin(const NonlinearSys &sys, const sets::Zonotope &R,
                                   const Linearized &lin, const std::optional<sets::Zonotope> &U0,
                                   const alg::Linearization &alg);


// The steps ---------------------------------------------------------------------------------------

/// The solution over a step of size dt from 0 for an error in a set around the origin, whose sets
/// live on one block of the state; `taylor` must outlive it.
std::function<sets::Zonotope(const sets::Zonotope &V)>
priv_guess_solution(const LinearSys &sys, TaylorLinSys &taylor, double dt, int eta);

/// The loop of CORA's linReach that every algorithm shares: 1.1 times `error` is the first guess,
/// solution(V) what an error in V adds to the step, error_over(R_guess) the error over the set
/// that a guess allows; while it exceeds the guess somewhere, it becomes the guess.
AbstractionError
priv_error_loop(const Tensor &error,
                const std::function<sets::Zonotope(const sets::Zonotope &V)> &solution,
                const std::function<AbstractionError(const sets::Zonotope &R_guess)> &error_over);

/// What the steps "lin" and "poly" from a polynomial zonotope share (CORA's linReach before the
/// error): the affine system at the center, R - x*, and its solution at the end of the step
/// (R_tp) and over it (R_ti), without the error.
struct PolyStepPieces {
    PolyStepPieces(const NonlinearSys &sys, const sets::PolyZonotope &R,
                   const std::optional<sets::Zonotope> &U, double dt, int eta);

    Linearized lin;
    sets::PolyZonotope R_delta;
    TaylorLinSys taylor;
    Blocks blocks;
    sets::Zonotope PU;
    BlockConstant Pu;
    sets::PolyZonotope R_tp, R_ti;
    std::optional<sets::Zonotope>
        U0; ///< the centered input set (CORA's params.U), none without inputs
};

/// Whether the step of "lin" from a polynomial zonotope is CORALean's linReachPolyLoopFloat: with
/// a linear step other than cora, at both tensor orders and either error_bound (the region check
/// does not apply to polynomial zonotopes).
bool priv_is_proven_poly_step(const alg::Linearization &alg);

/// Raises if R or U needs gradients: the steps with another linear step than cora compute on host
/// numbers and would silently miss terms.
void priv_check_differentiable(const sets::Zonotope &R, const std::optional<sets::Zonotope> &U);

/// One step of "lin" from a polynomial zonotope (CORA's linReach with alg 'lin' and a
/// polyZonotope): the dependency stays through the linear part, the error is a zonotope.
PolyNonlinearStep priv_lin_reach_poly(const NonlinearSys &sys, const sets::PolyZonotope &R,
                                      const Tensor &error, const std::optional<sets::Zonotope> &U,
                                      const alg::Linearization &alg);

/// The enclosure of the segments between the points of A and B, which have the factors and the
/// exponents of A (CORALean's encloseShared): the factors of A and one new one.
sets::PolyZonotope priv_poly_enclose_shared(const sets::PolyZonotope &A,
                                            const sets::PolyZonotope &B);

/// The same with its columns as they are (midpoints, half-differences, the center), none merged or
/// dropped: CORALean's encloseShared, which the window of poly-adaptive reduces.
sets::PolyZonotope priv_poly_enclose_columns(const sets::PolyZonotope &A,
                                             const sets::PolyZonotope &B);

/// CORA's constructor as CORALean's construct in the order of the first occurrences: zero
/// generators dropped, generators of equal exponents added.
sets::PolyZonotope priv_poly_construct(const sets::PolyZonotope &Z);


/// CORA's reduce(pZ, 'girard', order) as CORALean's reduceCora: past order * n generators the
/// shortest are boxed into the independent part, the zero independent generators stay (the
/// constructor of PolyZonotope drops them); the factors no generator reads are dropped.
sets::PolyZonotope priv_poly_reduce_cora(const sets::PolyZonotope &Z, int order);

/// One step of alg::Polynomialization from the polynomial zonotope R with the error of the step
/// before: CORALean's linReachPolyAdaptivePassFloat at the step size, both sets reduced.
PolyNonlinearStep priv_poly_reach(const NonlinearSys &sys, const sets::PolyZonotope &R,
                                  const Tensor &error, const std::optional<sets::Zonotope> &U,
                                  const alg::Polynomialization &alg);


/// The box 1/6 sum_j dz_j (dz' T_ij dz) of the third-order remainder over the box IHx of the
/// states (relative to lin.x_star) and IHu of the inputs, per component; none if the third
/// derivatives are identically 0.
std::optional<sets::Interval> priv_third_order_box(const NonlinearSys &sys,
                                                   const sets::Interval &IHx,
                                                   const std::optional<sets::Interval> &IHu,
                                                   const Linearized &lin);

/// The same from the expansion point (x_star, u_star) alone.
std::optional<sets::Interval> priv_third_order_box(const NonlinearSys &sys,
                                                   const sets::Interval &IHx,
                                                   const std::optional<sets::Interval> &IHu,
                                                   const Tensor &x_star, const Tensor &u_star);

/// The entries of a column (n, 1) as n tensors of shape (1, 1).
std::vector<Tensor> priv_column_entries(const Tensor &column);

/// tensorOrder 2: 1/2 dz' max|H_i| dz per component (r rows), over the nonzero entries of the
/// Hessians H (row-major (i, j, k)) and the largest |z - z*| per coordinate dz, as a column (r, 1).
Tensor priv_second_order_remainder(const std::vector<std::optional<tensor::Range>> &H,
                                   const std::vector<Tensor> &dz, int64_t r);

/// The error of order 3 of an equation g(x, u) with r components over the set R of the states and
/// the inputs U (none: no inputs), about the point (x*, u*): half the Hessian at the point over the
/// set, and the third derivatives over its box.
sets::Zonotope priv_output_error_third_order(const NonlinearSys &g, const Tensor &x_star,
                                             const Tensor &u_star, const sets::Zonotope &R,
                                             const std::optional<sets::Zonotope> &U);

/// The remainder of order 2 of g over the boxes of R and U, linearized at their centers: a box.
sets::Zonotope priv_second_order_error(const NonlinearSys &g, const sets::Zonotope &R,
                                       const std::optional<sets::Zonotope> &U);

/// The set {g(x, u) | x in R, u in U} of an equation g of r components: its linearization at the
/// centers and the remainder of the tensor order 2 or 3.
sets::Zonotope priv_equation_set(const NonlinearSys &g, const sets::Zonotope &R,
                                 const std::optional<sets::Zonotope> &U, int tensor_order);

/// The box joined with the origin, which is the linearization point in coordinates relative to it:
/// the region of a Lagrange remainder must contain the point it expands at (CORALean's repair).
sets::Interval priv_with_origin(const sets::Interval &I);

/// MATLAB's max(true_error ./ applied): NaN entries (0/0) are skipped, NaN if all are.
double priv_ratio_max(const Tensor &true_error, const Tensor &applied);

/// Whether some entry is above CORA's bound of an exploding error, 1e100.
bool priv_exploded(const Tensor &error);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
