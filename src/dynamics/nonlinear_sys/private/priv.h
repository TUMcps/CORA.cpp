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

/// The error of a step with alg "poly" (CORA's trueError, VerrorDyn): the bound per state (n, 1)
/// and the zonotope of the dynamic part.
struct PolyAbstractionError {
    Tensor bound;
    sets::Zonotope set;
};

/// What priv_poly_reach computes once per step for the static error (CORA's priv_precompStatError):
/// the Hessians H at the expansion point, the reduced set Zdelta of the states with the inputs 0,
/// and the static error as a polynomial zonotope.
struct PolyStaticError {
    std::vector<Tensor> H;
    sets::Zonotope Zdelta;
    sets::PolyZonotope error;
};


// The steps ---------------------------------------------------------------------------------------

/// The loop of CORA's linReach that every algorithm shares: the error is guessed as 1.1 times
/// `error`, error_over(R_guess) computes the error over the set that the guess allows (R_guess is
/// the solution of the guess), and while it exceeds the guess somewhere it becomes the guess.
AbstractionError
priv_error_loop(const Linearized &lin, TaylorLinSys &taylor, const Tensor &error, double dt,
                int eta,
                const std::function<AbstractionError(const sets::Zonotope &R_guess)> &error_over);

/// e^{A dt} Z, or (e^{A dt} - I) Z if `change`: by the enclosure of e^{A dt} on the lean backend
/// (TaylorLinSys::encloses), by e_adt else.
sets::PolyZonotope priv_poly_exp_map(TaylorLinSys &taylor, double dt, const sets::PolyZonotope &Z,
                                     bool change = false);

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

/// CORA's constructor as CORALean's construct in the order of the first occurrences: zero
/// generators dropped, generators of equal exponents added.
sets::PolyZonotope priv_poly_construct(const sets::PolyZonotope &Z);

/// CORA's zonotope(pZ) as CORALean's zonotopeFold: even generators halved, constant ones and the
/// other halves added into the center.
sets::Zonotope priv_poly_zonotope_fold(const sets::PolyZonotope &Z);

/// CORA's reduce(pZ, 'girard', order) as CORALean's reduceCora: past order * n generators the
/// shortest are boxed into the independent part, the zero independent generators stay (the
/// constructor of PolyZonotope drops them); the factors no generator reads are dropped.
sets::PolyZonotope priv_poly_reduce_cora(const sets::PolyZonotope &Z, int order);

/// One step from the polynomial zonotope R (CORA's linReach with alg "poly").
PolyNonlinearStep priv_poly_reach(const NonlinearSys &sys, const sets::PolyZonotope &R,
                                  const Tensor &error, const std::optional<sets::Zonotope> &U,
                                  const alg::Polynomialization &alg);

/// The static part of the error over Rdelta, a set relative to lin.x_star (CORA's
/// priv_precompStatError).
PolyStaticError priv_precomp_stat_error(const NonlinearSys &sys, const sets::PolyZonotope &Rdelta,
                                        const Linearized &lin, bool has_inputs,
                                        const alg::Polynomialization &alg);

/// The error over Rall, with Rdiff the set of the differences of the states over the step (CORA's
/// priv_abstrerr_poly, tensorOrder 3).
PolyAbstractionError priv_abstrerr_poly(const NonlinearSys &sys, const sets::PolyZonotope &Rall,
                                        const sets::PolyZonotope &Rdiff, const Linearized &lin,
                                        const std::optional<sets::Zonotope> &U0,
                                        const PolyStaticError &stat,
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

/// The box joined with the origin, which is the linearization point in coordinates relative to it:
/// the region of a Lagrange remainder must contain the point it expands at (CORALean's repair).
sets::Interval priv_with_origin(const sets::Interval &I);

/// MATLAB's max(true_error ./ applied): NaN entries (0/0) are skipped, NaN if all are.
double priv_ratio_max(const Tensor &true_error, const Tensor &applied);

/// Whether some entry is above CORA's bound of an exploding error, 1e100.
bool priv_exploded(const Tensor &error);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
