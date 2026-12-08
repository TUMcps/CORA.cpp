// reach - an outer approximation of the reachable set of a differential-algebraic system
//
// The sets enclose the states of x' = f(x, y, u), 0 = g(x, y, u) for x(t_start) in X0, with the
// inputs u around the nominal input of each step, up to t_final. The first step (init_reach) makes
// the algebraic variables consistent with the center of the initial set and linearizes from there
// with the error 0; every later step (post) starts from the set at the end of the one before, its
// error bounds and the algebraic variables over it, and reduces both new sets to zonotope_order.
// The constant input of step k is row k of the nominal input.
//
// Raises Error::wrong_value if the problem has no initial_set or y0_guess, the horizon is not 0 <=
// t_start < t_final < inf, an option is out of range, or a decomposition leaves a state or
// constraint without a subsystem; Error::not_supported if the initial set is no single zonotope of
// dimension n or the problem sets a field the system does not use; Error::dimension_mismatch if
// y0_guess, input_set, input, the errors of the step or a subsystem's selection matrices have the
// wrong shape.
//
// Syntax:
//           R = sys.reach(problem, alg);
//           R = sys.reach(problem, alg, decomposition);
//           R = sys.reach(problem, custom, decomposition);
//           s = sys.init_reach(problem, alg);
//           s = sys.init_reach(problem, alg, decomposition);
//           s = sys.post(step, problem, u_trans, alg);
//           s = sys.post(step, problem, u_trans, alg, decomposition);
//
// Inputs:
//           sys - a differential-algebraic system with n states, m inputs and p algebraic variables
//           problem - the reach problem: initial_set is one zonotope of dimension n; y0_guess is
//             the guess of the algebraic variables (p); input_set is one zonotope of dimension m,
//             none for no uncertainty; input is the nominal input, one (m) or one row per step (K,
//             m); t_start >= 0 and t_final are the time horizon; the other fields are not used
//           alg - alg::DaeLinearization: reads time_step, taylor_terms, zonotope_order,
//             tensor_order (2 only), error_order, max_error_x and max_error_y
//           decomposition - the subsystems that the remainder is evaluated on, or none for the
//             whole system; optional, default: none
//           step - the step before: the sets and the errors of the states and algebraic variables
//           u_trans - the nominal input of the step (m)
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           R - time_interval[k] encloses the states over [t_start + k dt, t_start + (k+1) dt],
//             time_point[k] those at the step times, algebraic[k] the algebraic variables over the
//             step
//           s - the step: the sets over the step and at its end, the algebraic variables, and the
//             errors
//
// See also: linearize, simulate, NonlinearSys::reach
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Reachability analysis of nonlinear differential-algebraic
//        systems", IEEE Transactions on Automatic Control 59(2), 2014, pp. 371-383.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/reach.m
// CORA: contDynamics/@nonlinDASys/initReach.m
// CORA: contDynamics/@nonlinDASys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv.h"
#include "cont_dynamics/nonlin_das_sys/private/priv.h"
#include "cora/cont_dynamics/algorithms/custom.h"
#include "cora/cont_dynamics/algorithms/dae_linearization.h"
#include "cora/cont_dynamics/algorithms/dae_reach.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The checks --------------------------------------------------------------------------------------

/// Whether M is a matrix of the shape (rows, columns).
bool aux_has_shape(const Tensor &M, int64_t rows, int64_t columns) {
    return M.defined() && M.shape() == std::vector<int64_t>({rows, columns});
}

/// Raises if the inputs of aux_validate_decomposition are wrong.
void aux_check_inputs(const NonlinDASys &sys, const DaeDecomposition &dec) {
    const int64_t n = sys.dim(), p = sys.constraint_dim(), m = sys.input_dim();
    // the subsystems and the voltages
    if (!(!dec.subsystems.empty() && dec.v_gen.defined() && dec.v_gen.ndim() == 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("reach: a decomposition needs subsystems and the voltages "
                              "v_gen as a vector (nv)"));
    }
    const int64_t nv = dec.v_gen.shape()[0];
    std::vector<double> owned_x(std::size_t(n), 0.0), owned_y(std::size_t(p), 0.0);
    for (const DaeSubsystem &s : dec.subsystems) {
        const int64_t ni = s.sys.dim(), pi = s.sys.constraint_dim(), mi = s.sys.input_dim();
        if (!(aux_has_shape(s.X, ni, n) && aux_has_shape(s.Y, pi, p) &&
              aux_has_shape(s.Uv, mi, nv) && aux_has_shape(s.Uy, mi, p) &&
              aux_has_shape(s.Uu, mi, m))) {
            CORA_FAIL(Error::dimension_mismatch,
                      std::string("reach: the selection matrices of a subsystem must be "
                                  "X (n_i, n), Y (p_i, p), Uv (m_i, nv), Uy (m_i, p) and "
                                  "Uu (m_i, m) for its n_i, p_i and m_i"));
        }
        // every column of a selection matrix with an entry is owned
        const std::vector<double> X = s.X.data(), Y = s.Y.data();
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < ni; ++i) {
                owned_x[std::size_t(j)] += std::abs(X[std::size_t(i * n + j)]);
            }
        }
        for (int64_t j = 0; j < p; ++j) {
            for (int64_t i = 0; i < pi; ++i) {
                owned_y[std::size_t(j)] += std::abs(Y[std::size_t(i * p + j)]);
            }
        }
    }
    for (const double v : owned_x) {
        if (!(v > 0)) {
            CORA_FAIL(Error::wrong_value,
                      std::string("reach: a state of the system is owned by no subsystem"));
        }
    }
    for (const double v : owned_y) {
        if (!(v > 0)) {
            CORA_FAIL(Error::wrong_value,
                      std::string("reach: a constraint of the system is owned by no subsystem"));
        }
    }
}

/// The checks of a decomposition against the whole system: the shapes of the selection matrices,
/// and that every state and every constraint is owned by some subsystem (an unowned row would have
/// no remainder).
void aux_validate_decomposition(const NonlinDASys &sys, const DaeDecomposition &dec) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(sys, dec);
    }
}

/// Raises if the inputs of aux_validate_problem are wrong.
void aux_check_inputs(const NonlinDASys &sys, const ReachProblem<> &problem) {
    const int64_t n = sys.dim(), p = sys.constraint_dim(), m = sys.input_dim();
    // the fields the system uses, what the problem needs, then the shapes of its sets
    reject_unused("reach", problem, Uses::input | Uses::y0_guess | Uses::t_start);
    if (!(problem.initial_set.has_value() && problem.y0_guess.has_value())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("reach: the problem needs an initial_set and a y0_guess"));
    }
    // the horizon
    if (!(problem.t_final > problem.t_start && problem.t_final < 1e300 && problem.t_start >= 0)) {
        CORA_FAIL(Error::wrong_value, "reach: t_final must be above t_start >= 0, got " +
                                          std::to_string(problem.t_start) + " and " +
                                          std::to_string(problem.t_final));
    }
    if (!(aux_has_shape(problem.initial_set->center().expand_dims(-1), n, 1) &&
          problem.initial_set->generators().matrix_transpose().shape().size() == 2)) {
        CORA_FAIL(Error::not_supported,
                  "reach: the initial set must be one zonotope of the dimension " +
                      std::to_string(n) + "; batches are not supported");
    }
    // the guess of y, the input set and the constant inputs
    if (!(problem.y0_guess->shape() == std::vector<int64_t>({p}))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "reach: y0_guess must be a vector (" + std::to_string(p) + ")");
    }
    if (!(!problem.input_set ||
          (m > 0 && aux_has_shape(problem.input_set->center().expand_dims(-1), m, 1)))) {
        CORA_FAIL(Error::dimension_mismatch, "reach: the input set must be one zonotope of the " +
                                                 std::to_string(m) + " inputs (the system has " +
                                                 (m == 0 ? "none" : "them") + ")");
    }
    if (!(!problem.input || (m > 0 && (problem.input->ndim() == 1 || problem.input->ndim() == 2) &&
                             problem.input->shape().back() == m))) {
        CORA_FAIL(Error::dimension_mismatch, "reach: input must be one input (" +
                                                 std::to_string(m) + ") or one row per step (K, " +
                                                 std::to_string(m) + ")");
    }
}

/// The checks of a reach problem against the system.
void aux_validate_problem(const NonlinDASys &sys, const ReachProblem<> &problem,
                          const DaeDecomposition *decomposition) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(sys, problem);
    }

    // the decomposition against the whole system
    if (decomposition) {
        aux_validate_decomposition(sys, *decomposition);
    }
}

/// The constant input of step k (0-based): row k of u_trans, the one input of a vector, or 0.
Tensor aux_u_trans(const ReachProblem<> &problem, const Tensor &like, int64_t m, int k) {
    if (!problem.input) {
        return like.zeros_like({m});
    }
    if (problem.input->ndim() == 1) {
        return *problem.input;
    }
    const int64_t steps = problem.input->shape()[0];
    if (k >= steps && steps != 1) {
        CORA_FAIL(Error::dimension_mismatch, "reach: input has " + std::to_string(steps) +
                                                 " rows, one per step, and step " +
                                                 std::to_string(k + 1) + " has none");
    }
    return problem.input->slice(-2, steps == 1 ? 0 : k, steps == 1 ? 1 : k + 1).squeeze(-2);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinDASys::post are wrong.
void aux_check_inputs(const NonlinDASys &self, const ReachProblem<> &problem,
                      const DaeDecomposition *decomposition, const alg::DaeReach &alg,
                      const DaeStep &step, int64_t n, int64_t p) {
    aux_validate_problem(self, problem, decomposition);
    validate_options(alg);
    if (!(step.error_x.defined() && step.error_x.shape() == std::vector<int64_t>({n, 1}) &&
          step.error_y.defined() && step.error_y.shape() == std::vector<int64_t>({p, 1}))) {
        CORA_FAIL(Error::dimension_mismatch, "post: the errors of the step must be columns (" +
                                                 std::to_string(n) + ", 1) and (" +
                                                 std::to_string(p) + ", 1)");
    }
}

/// Raises if the inputs of NonlinDASys::init_reach and reach are wrong.
template <class Alg>
void aux_check_inputs(const NonlinDASys &sys, const ReachProblem<> &problem,
                      const DaeDecomposition *decomposition, const Alg &alg) {
    aux_validate_problem(sys, problem, decomposition);
    validate_options(alg);
}
/// The reach set with the start set and the step size, before any step.
ReachSet<> aux_start(const Zonotope &initial_set, double time_step) {
    ReachSet<> R;
    R.time_step = time_step;
    R.time_point.push_back(initial_set);
    return R;
}
/// Appends the sets of one step to the reach set.
void aux_append(ReachSet<> &R, const DaeStep &step) {
    R.time_interval.push_back(step.time_interval);
    R.time_point.push_back(step.time_point);
    R.algebraic.push_back(step.algebraic);
}
} // namespace


// ===========================================  MAIN  =========================================== //

// The steps ---------------------------------------------------------------------------------------

// The first step: y consistent with the center of the initial set, the errors 0.
DaeStep NonlinDASys::init_reach(const ReachProblem<> &problem, const alg::DaeReach &alg,
                                const DaeDecomposition *decomposition) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, decomposition, alg);
    }

    // 1. the options of the algorithm
    const alg::DaeLinearization &options = std::get<alg::DaeLinearization>(alg);
    // 2. the initial set
    const Zonotope &R0 = *problem.initial_set;
    // 3. the constant input of the first step
    const Tensor u_trans = aux_u_trans(problem, R0.center(), m_, 0);
    // 4. the input at the center of the input set
    const Tensor u_star = problem.input_set ? problem.input_set->center() + u_trans : u_trans;
    // 5. the algebraic variables consistent with the center
    const Tensor y0 =
        consistent_initial_state(R0.center(), *problem.y0_guess, u_star).expand_dims(-1);
    // 6. the step from the start with the errors 0
    return priv_dae_lin_reach(*this, R0, y0, R0.center().expand_dims(-1).zeros_like(),
                              y0.zeros_like(), problem.input_set, u_trans, decomposition, options);
}

// post reduces the sets that init_reach returns, and keeps the errors.
DaeStep NonlinDASys::post(const DaeStep &step, const ReachProblem<> &problem, const Tensor &u_trans,
                          const alg::DaeReach &alg, const DaeDecomposition *decomposition) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, decomposition, alg, step, n_, p_);
    }

    // 1. the options of the algorithm
    const alg::DaeLinearization &options = std::get<alg::DaeLinearization>(alg);
    // 2. the step from the end of the one before
    DaeStep next = priv_dae_lin_reach(
        *this, step.time_point, step.algebraic.center().expand_dims(-1), step.error_x, step.error_y,
        problem.input_set, u_trans, decomposition, options);
    // 3. the set at the end of the step, reduced
    next.time_point = next.time_point.reduce(options.zonotope_order);
    // 4. the set over the step, reduced
    next.time_interval = next.time_interval.reduce(options.zonotope_order);
    // 5. the step
    return next;
}


// The reachable sets ------------------------------------------------------------------------------

// The start set, the first step, then the step after each one.
ReachSet<> NonlinDASys::reach(const ReachProblem<> &problem, const alg::DaeReach &alg,
                              const DaeDecomposition *decomposition) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, decomposition, alg);
    }

    // 1. the step size
    const double time_step = std::get<alg::DaeLinearization>(alg).time_step;
    // 2. the number of steps
    const int steps = priv_num_steps(problem.t_final - problem.t_start, time_step);
    // 3. the start set
    ReachSet<> R = aux_start(*problem.initial_set, time_step);
    // 4. the first step
    DaeStep step = init_reach(problem, alg, decomposition);
    // 5. the sets of each step, then the step after it
    for (int k = 1; k <= steps; ++k) {
        aux_append(R, step);
        if (k < steps) {
            step = post(step, problem, aux_u_trans(problem, step.time_point.center(), m_, k), alg,
                        decomposition);
        }
    }
    // 6. the reachable sets
    return R;
}


// An algorithm of one's own -----------------------------------------------------------------------

ReachSet<>
NonlinDASys::reach(const ReachProblem<> &problem,
                   const alg::Custom<ReachSet<>(const NonlinDASys &, const ReachProblem<> &,
                                                const DaeDecomposition *)> &alg,
                   const DaeDecomposition *decomposition) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, decomposition, alg);
    }

    // 1. the reachable sets, computed by the algorithm of the user
    return alg.run(*this, problem, decomposition);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
