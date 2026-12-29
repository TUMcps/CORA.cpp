// dae_linearization_adaptive - the steps of reach of an algebraic system with tuned step sizes
//
// The loop over the passes of one step is that of the nonlinear systems (priv_adaptive_step); a
// pass is a step of dae_linearization at a given step size, which bounds the algebraic variables
// too. A pass that does not converge is repeated at half the step size. The linearization error has
// the order 2 of the Hessian.
//
// Syntax:
//           Steps<> S = alg.start(sys, problem, decomposition);
//
// Inputs:
//           alg - the options
//           sys - a differential-algebraic system
//           problem - the reach problem; input, if given, is one constant vector
//           decomposition - has no effect
//
// Outputs:
//           S - the steps, each with the algebraic variables
//
// See also: priv_adaptive_step, dae_linearization
//
// References:
//    [1] M. Wetzlinger, A. Kulmburg, M. Althoff. "Adaptive parameter tuning for reachability
//        analysis of nonlinear systems", HSCC 2021.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinDASys/reach_adaptive.m
// CORA: contDynamics/@nonlinDASys/linReach_adaptive.m
// CORA: contDynamics/@nonlinDASys/private/priv_abstractionError_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization_adaptive.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlin_das_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive_step.h"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;
using namespace cora::tensor;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The tuning --------------------------------------------------------------------------------------

/// The state of the tuning, and the algebraic variables at the start of the step: a guess of y at
/// the center and, after the first step, their relation to the states.
struct DaeState : AdaptiveState {
    using AdaptiveState::AdaptiveState;
    Tensor y;
    std::optional<DaeRelation> relation;
};

/// One pass: the step at a step size, and what the tuning reads of it.
struct DaePass : AdaptivePass {
    DaeStep step;
};


// A pass ------------------------------------------------------------------------------------------

/// Whether no state has a linearization error.
bool aux_no_error(const std::vector<char> &zero) {
    return std::all_of(zero.begin(), zero.end(), [](char z) { return z != 0; });
}

/// The tuning for a differential-algebraic system.
struct DaeTune {
    const NonlinDASys &sys;
    const NonlinearSys &dynamics; ///< f with the states x and the inputs (y, u)
    const std::optional<Zonotope> &U;
    const Tensor &u_trans;
    const DaeLinearizationAdaptive &alg;
    double t_final;
    double decr_factor, zeta_z;
    std::vector<double> zeta_phi;
    std::optional<double> d_h_used;
    int fuel;
    mutable std::vector<std::pair<double, DaeStep>> passes; ///< the passes of the step

    /// The state is kept: there is one tensor order.
    DaeState start(const DaeState &st, bool) const { return st; }

    /// One step of dae_linearization at the step size, from the admissible errors of x and y; none
    /// if it does not converge.
    std::optional<DaePass> run_pass(const DaeState &st, double time_step, const Vec &err) const {
        const auto n = sys.dim();
        const Tensor all = priv_column(st.R.center().expand_dims(-1), err);
        const Tensor error_x = all.slice(0, 0, n), error_y = all.slice(0, n, all.size(0));
        const DaeLinearization options{.time_step = time_step,
                                       .taylor_terms = alg.taylor_terms,
                                       .zonotope_order = alg.zonotope_order};
        std::optional<DaeStep> step;
        try {
            step = priv_dae_reach_step(sys, st.R, st.y, st.relation ? &*st.relation : nullptr,
                                       error_x, error_y, U, u_trans, options);
        } catch (const Error &e) {
            // the step size is too large for the loops of the step
            if (e.id() != Error::not_converged) {
                std::rethrow_exception(std::current_exception());
            }
            return std::nullopt;
        }
        passes.emplace_back(time_step, *step);
        if (std::vector<DaePassRecord> *record = priv_dae_pass_record()) {
            record->push_back({st.R, st.y, st.relation, error_x, error_y, time_step, *step});
        }
        return pass(st, time_step, *step);
    }

    /// What the tuning reads of a step.
    DaePass pass(const DaeState &st, double time_step, const DaeStep &step) const {
        const DaeLinearized L =
            sys.linearize(st.R.center(), st.y.squeeze(-1), U, u_trans, time_step);
        const Tensor &e = step.error_x;
        const Vec error = e.data();
        Vec both = error;
        const Vec error_y = step.error_y.data();
        both.insert(both.end(), error_y.begin(), error_y.end());
        std::vector<char> zero;
        for (const double v : error) {
            zero.push_back(v <= 0);
        }
        const Zonotope V(e.squeeze(-1).zeros_like(), e.diag());
        const Tensor &A = L.sys.A();
        Vec radius = priv_error_radius_float(A, time_step, alg.taylor_terms, V);
        // without any error: a gain that keeps the horizon, not 0, which shortens it forever
        if (aux_no_error(zero)) {
            radius = Vec(radius.size(), time_step);
        }
        return {AdaptivePass{step.time_interval, step.time_point, A, L.x_star.data(),
                             step.time_interval, both, std::move(radius), zero},
                step};
    }

    /// The orders of the error from the pattern of A and the Hessian of f at the point.
    DaeState update_orders(const DaeState &st, bool veryfirststep, const DaePass &P) const {
        DaeState out = st;
        if (aux_no_error(P.gzero)) {
            out.orders = std::vector<int>(P.gzero.size(), 0);
            out.minorder = 0;
            return out;
        }
        OrdersState o{st.zero_width, st.orders, st.minorder};
        const Tensor c = Tensor::concat({P.step.relation.y.reshape({sys.constraint_dim()}),
                                         U ? U->center() + u_trans : u_trans},
                                        0);
        const Zonotope inputs(c, c.zeros_like({0, c.size(0)}));
        priv_update_orders(dynamics, inputs, st.R.center().expand_dims(-1), priv_row_sums(st.R),
                           veryfirststep, P.A, P.xs, P.gzero, 0, o);
        out.zero_width = o.zero_width;
        out.orders = o.orders;
        out.minorder = o.minorder;
        return out;
    }

    /// The state is kept after the last run.
    DaeState after_run(const DaeState &st, const DaePass &, double, bool) const { return st; }

    /// The size of the set at the start.
    double radius(const DaeState &st) const { return priv_norm_up(priv_row_sums(st.R)); }

    /// The dimensions that the estimate of the gain reads.
    std::vector<char> est_mask(const std::vector<char> &mask) const { return mask; }

    /// The pass that the step of the size took.
    const DaeStep &taken(double time_step) const {
        std::size_t k = passes.size() - 1;
        while (k > 0 && passes[k].first != time_step) {
            --k;
        }
        return passes[k].second;
    }
};


// The steps ---------------------------------------------------------------------------------------

/// f as a system with the states x and the inputs (y, u).
NonlinearSys aux_dynamics(const NonlinDASys &sys) {
    const std::vector<Expr> &all = priv_dae_stacked(sys).expressions();
    const std::vector<Expr> f(all.begin(), all.begin() + sys.dim());
    // the variables keep their numbers: x, then y, then u
    return NonlinearSys([f](const std::vector<Expr> &, const std::vector<Expr> &) { return f; },
                        sys.dim(), sys.constraint_dim() + sys.input_dim());
}

/// The steps: the system, the problem and the state that the tuning carries.
class DaeAdaptiveSteps {
  public:
    DaeAdaptiveSteps(const NonlinDASys &sys, const ReachProblem<> &problem,
                     const DaeLinearizationAdaptive &options)
        : sys_(&sys), dynamics_(aux_dynamics(sys)), options_(options), U_(problem.input_set),
          u_trans_(priv_dae_input(problem, problem.initial_set->center(), sys.input_dim(), 0)),
          X0_(*problem.initial_set), t_final_(problem.t_final - problem.t_start),
          st_(X0_, sys.dim(), 0.0) {
        // y consistent with the center, and the errors of x and y, 0
        const Tensor u_star = U_ ? U_->center() + u_trans_ : u_trans_;
        st_.y =
            sys.consistent_initial_state(X0_.center(), *problem.y0_guess, u_star).expand_dims(-1);
        const auto size = std::size_t(sys.dim() + sys.constraint_dim());
        st_.err_adm_horizon = st_.err_adm_deltatopt = Vec(size, 0.0);
    }

    /// The initial set.
    Zonotope initial() const { return X0_; }

    /// The next step with the step size that the tuning chose, none at the end of the horizon.
    std::optional<Step<>> next() {
        // 1. the analysis ends at the horizon; it fails where the step sizes converge to 0 before
        if (!priv_adaptive_continues(st_.steps, st_.t, t_final_)) {
            priv_check_horizon_reached(st_.t, t_final_);
            return std::nullopt;
        }
        // 2. the step of the tuned size, and its algebraic variables for the next one
        const DaeTune tune{*sys_,
                           dynamics_,
                           U_,
                           u_trans_,
                           options_,
                           t_final_,
                           options_.decr_factor,
                           options_.zeta_z,
                           options_.zeta_phi,
                           std::nullopt,
                           options_.fuel,
                           {}};
        st_ = priv_adaptive_step<DaeState, DaePass>(tune, st_);
        const DaeStep &taken = tune.taken(st_.time_step);
        st_.y = taken.algebraic.center().expand_dims(-1);
        st_.relation = taken.relation;
        // 3. both sets reduced for the next step
        st_.R = st_.R.reduce_adaptive(options_.zeta_z);
        st_.Rti = st_.Rti.reduce_adaptive(options_.zeta_z * 5);
        // 4. the step: its sets, its length, the exact time at its end and y
        return Step<>{st_.R, st_.Rti, st_.time_step, st_.t.nearest(), taken.algebraic};
    }

  private:
    const NonlinDASys *sys_;
    NonlinearSys dynamics_;
    DaeLinearizationAdaptive options_;
    std::optional<Zonotope> U_;
    Tensor u_trans_;
    Zonotope X0_;
    double t_final_;
    DaeState st_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

Steps<> DaeLinearizationAdaptive::start(const NonlinDASys &sys, const ReachProblem<> &problem,
                                        const DaeDecomposition * /*decomposition*/) const {
    // 1. a horizon that the loop can step over
    priv_check_adaptive_horizon(problem.t_final - problem.t_start);
    // 2. one constant input: the steps are not known in advance
    if (problem.input && problem.input->ndim() == 2 && problem.input->size(0) > 1) {
        CORA_FAIL(Error::not_supported,
                  std::string("an input per step needs steps of a fixed size (dae_linearization)"));
    }
    // 3. the steps
    return Steps<>(DaeAdaptiveSteps(sys, problem, *this));
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
