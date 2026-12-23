// priv_dae_lin_reach - one step of a differential-algebraic system by linearization
//
// The step linearizes at (x*, y*, u*), solves the affine system from R - x* by one step of
// LinearSys, and adds the solution of the linearization error L. L is not known before the step:
// its bounds on f and on g are guessed as 1.1 times those of the step before (0 at the first),
// the set of the step is enlarged by the solution of the guess, and the error over that set is
// computed (priv_dae_lin_error). While a bound exceeds its guess somewhere, the guess becomes the
// bound and the loop repeats; then the solution of the error is added to both sets. A maximum that
// skips NaN keeps an error of 0 over a guess of 0 out of the count. An error beyond the largest
// one allowed would split the set; the split is not ported and the step fails with not_supported.
// A step whose sets, also that of y, have NaN or infinite entries fails with reach_set_explosion.
//
// Syntax:
//           DaeStep s = priv_dae_lin_reach(sys, R, y0, error_x, error_y, U, u_trans, dec, alg);
//
// Inputs:
//           sys - the system
//           R - the set at the start
//           y0 - a guess of y at the center of R
//           error_x - the bound of the error of f of the step before
//           error_y - the bound of the error of g of the step before
//           U - the input set
//           u_trans - the constant input
//           dec - the decomposition into subsystems, or none
//           alg - the algorithm
//
// Outputs:
//           s - the sets over the step and at its end, y over the step, the bounds of this step
//
// See also: priv_dae_lin_error, NonlinDASys::linearize, LinearSys::one_step

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@nonlinDASys/linReach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_steps.h"
#include "dynamics/nonlin_das_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The bounds --------------------------------------------------------------------------------------

/// MATLAB's max(a, b) of two numbers, either of which may be NaN: NaN only if both are.
double aux_max(double a, double b) {
    if (std::isnan(a)) {
        return b;
    }
    if (std::isnan(b)) {
        return a;
    }
    return std::max(a, b);
}

/// The bound per entry as a column: `limit` if given, else infinity.
Tensor aux_limit(const std::vector<double> &limit, const Tensor &like, int64_t n) {
    if (limit.empty()) {
        return like.full_like({n, 1}, std::numeric_limits<double>::infinity());
    }
    return Tensor::like(like, limit, {n, 1});
}


// The guess of the error --------------------------------------------------------------------------

/// The guesses of the error bounds on f and on g, and how the error over them compares.
struct Guess {
    Guess(const Tensor &error_x, const Tensor &error_y)
        : bound_x(error_x), bound_y(error_y), applied_x(error_x), applied_y(error_y) {}

    Tensor bound_x, bound_y, applied_x, applied_y;
    double perf_x = std::numeric_limits<double>::infinity();
    double perf_y = std::numeric_limits<double>::infinity();
    double perf = 0;
    std::optional<DaeError> err;
};

/// A bound that was exceeded becomes 1.1 times the bound found.
void aux_enlarge(Guess &g) {
    if (g.perf_x > 1) {
        g.applied_x = g.bound_x * 1.1;
    }
    if (g.perf_y > 1) {
        g.applied_y = g.bound_y * 1.1;
    }
}

/// The error over the set that the guess allows: the step set enlarged by the solution of the
/// guess.
DaeError aux_error_over_guess(const NonlinDASys &sys, const DaeLinearized &lin, AffineStep &step,
                              const std::optional<Zonotope> &U0,
                              const DaeDecomposition *decomposition, const Guess &g,
                              const alg::DaeLinearization &alg) {
    const Zonotope V_x = Zonotope(g.applied_x.zeros_like().squeeze(-1), g.applied_x.diag());
    const Zonotope V_y = Zonotope(g.applied_y.zeros_like().squeeze(-1), g.applied_y.diag());
    const Zonotope R_all = priv_particular_time_varying(lin.sys, step.taylor, step.blocks,
                                                        V_x + V_y.linear_map(lin.CF_inv),
                                                        alg.time_step, alg.taylor_terms)[0];
    return priv_dae_lin_error(sys, lin, step.time_interval + R_all, V_y, U0, decomposition, alg);
}

/// The bounds against the guesses, and against the largest errors allowed.
void aux_compare(Guess &g, const Tensor &max_x, const Tensor &max_y) {
    g.perf_x = priv_ratio_max(g.err->bound_x, g.applied_x);
    g.perf_y = priv_ratio_max(g.err->bound_y, g.applied_y);
    g.perf = aux_max(priv_ratio_max(g.err->bound_x, max_x), priv_ratio_max(g.err->bound_y, max_y));
    g.bound_x = g.err->bound_x;
    g.bound_y = g.err->bound_y;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The step ----------------------------------------------------------------------------------------

// NOLINT(length): the loop of the error guess, one call per step
DaeStep priv_dae_lin_reach(const NonlinDASys &sys, const Zonotope &R, const Tensor &y0,
                           const Tensor &error_x, const Tensor &error_y,
                           const std::optional<Zonotope> &U, const Tensor &u_trans,
                           const DaeDecomposition *decomposition,
                           const alg::DaeLinearization &alg) {
    // 1. the sizes of the system
    const int64_t n = sys.dim(), p = sys.constraint_dim(), m = sys.input_dim();
    // 2. the affine system
    const DaeLinearized lin = sys.linearize(R.center(), y0.squeeze(-1), U, u_trans, alg.time_step);
    // 3. its step from R - x*
    AffineStep step = priv_affine_step(lin.sys, R - lin.x_star, lin.U, lin.u_const, alg.time_step,
                                       alg.taylor_terms);
    // 4. the centered input set; without one, the input 0
    const std::optional<Zonotope> U0 = priv_centered_inputs(R.center().expand_dims(-1), m, U);
    // 5. the largest errors allowed
    const Tensor max_x = aux_limit(alg.max_error_x, R.center().expand_dims(-1), n);
    const Tensor max_y = aux_limit(alg.max_error_y, R.center().expand_dims(-1), p);
    // 6. the guess of the error: the bounds of the step before
    Guess g(error_x, error_y);
    // 7. guessed, checked over the set it allows, and enlarged until it holds
    while ((g.perf_x > 1 || g.perf_y > 1) && g.perf <= 1) {
        // a. a bound that was exceeded becomes 1.1 times the bound found
        aux_enlarge(g);
        // b. the error over the set that the guess allows
        g.err = aux_error_over_guess(sys, lin, step, U0, decomposition, g, alg);
        // c. the bounds against the guesses, and against the largest errors allowed
        aux_compare(g, max_x, max_y);
        // d. the error has not exploded
        priv_check_exploded(g.err->bound);
    }
    // 8. an error beyond the largest allowed would split the set
    if (g.perf > 1) {
        CORA_FAIL(Error::not_supported,
                  "the linearization error exceeds max_error_x or max_error_y, where CORA "
                  "splits the set; its split reads an undefined variable and aborts, and is not "
                  "ported");
    }
    // 9. the solution of the error moves both sets
    const Zonotope R_error = priv_particular_time_varying(
        lin.sys, step.taylor, step.blocks, g.err->set, alg.time_step, alg.taylor_terms)[0];
    // 10. the sets return to the coordinates of the state
    DaeStep out{(step.time_interval + lin.x_star) + R_error,
                (step.time_point + lin.x_star) + R_error, g.err->algebraic, g.bound_x, g.bound_y};
    // 11. the sets of x and of y must be finite
    priv_check_finite(out.time_interval);
    priv_check_finite(out.time_point);
    priv_check_finite(out.algebraic);
    // 12. the step
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
