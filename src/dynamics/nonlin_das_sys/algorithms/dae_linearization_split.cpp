// dae_linearization_split - the algorithm "dae_linearization_split" of NonlinDASys::reach
//
// A step of dae_linearization per set; where the linearization error of the states exceeds
// max_error_x or the radius of w exceeds max_error_y, the set is halved along a dimension and each
// half takes the step [1]. The dimension is the one whose lower half has the smallest largest
// error over these bounds. The relation of y of a set holds on its halves.
//
// Syntax:
//           ReachSet<> R = alg.run(sys, problem, nullptr);
//
// Inputs:
//           sys - a differential-algebraic system
//           problem - the problem of dae_linearization
//
// Outputs:
//           R - the sets, per step time all halves, with the algebraic variables
//
// See also: dae_linearization_split.h, dae_linearization.cpp
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Reachability analysis of nonlinear differential-algebraic
//        systems", IEEE Transactions on Automatic Control 59(2), 2014, pp. 371-383.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@nonlinDASys/initReach.m
// CORA: contDynamics/@nonlinDASys/private/priv_select.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization_split.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/nonlin_das_sys/private/priv.h"
#include "global/horizon_step.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The splitting -----------------------------------------------------------------------------------

/// A set at a step time: the step before it (none at the start) and the guess of y.
struct Branch {
    Zonotope R;
    Tensor y0, error_x, error_y;
    std::optional<DaeRelation> relation;
};

/// The largest entry of e over its bound.
double aux_ratio(const Tensor &e, const std::vector<double> &bound) {
    const std::vector<double> v = e.data();
    double worst = 0;
    for (std::size_t i = 0; i < bound.size(); ++i) {
        worst = std::max(worst, v[i] / bound[i]);
    }
    return worst;
}

/// The steps of one step time, over the sets of the step before.
struct SplitStep {
    const NonlinDASys &sys;
    const ReachProblem<> &problem;
    const DaeLinearization &alg;
    const DaeLinearizationSplit &split;
    int k;
    std::vector<Branch> next;
    std::vector<DaeStep> done;
    int splits = 0; ///< the sets added by splitting in this step time

    DaeStep step(const Branch &b, const Zonotope &R) const {
        const Tensor u_trans = priv_dae_input(problem, R.center(), sys.input_dim(), k);
        const DaePoint P = priv_dae_point(sys, R, b.y0, problem.input_set, u_trans, alg.time_step);
        const DaeRelation rel =
            b.relation ? *b.relation : priv_dae_start(sys, P, R, problem.input_set, u_trans);
        return priv_dae_step(sys, P, R, rel, b.error_x, b.error_y, problem.input_set, u_trans, alg);
    }

    double ratio(const DaeStep &s) const {
        return std::max(aux_ratio(s.error_x, split.max_error_x),
                        aux_ratio(s.error_y, split.max_error_y));
    }

    /// The dimension whose lower half has the least error over the bounds.
    int64_t dimension(const Branch &b) const {
        int64_t best = 0;
        double least = std::numeric_limits<double>::infinity();
        for (int64_t d = 0; d < sys.dim(); ++d) {
            const double r = ratio(step(b, b.R.split(d).first));
            if (r < least) {
                least = r;
                best = d;
            }
        }
        return best;
    }

    /// Steps the branch, recursively over its halves.
    void run(const Branch &b) {
        DaeStep s = step(b, b.R);
        if (ratio(s) <= 1.0) {
            priv_check_finite(s.time_interval);
            priv_check_finite(s.time_point);
            priv_check_finite(s.algebraic);
            next.push_back({s.time_point, s.algebraic.center().expand_dims(-1), s.error_x,
                            s.error_y, s.relation});
            done.push_back(std::move(s));
            return;
        }
        // a split adds a set; one that never succeeds must end too
        if (std::ssize(next) + ++splits >= split.max_sets) {
            CORA_FAIL(Error::reach_set_explosion,
                      "more than max_sets sets; max_error may be too small");
        }
        const auto [lower, upper] = b.R.split(dimension(b));
        run({lower, b.y0, b.error_x, b.error_y, b.relation});
        run({upper, b.y0, b.error_x, b.error_y, b.relation});
    }
};

/// Raises unless the bounds are empty or a positive entry per variable.
void aux_check_bound(const std::vector<double> &bound, int64_t n, const char *what) {
    if (!bound.empty() &&
        (std::ssize(bound) != n ||
         !std::all_of(bound.begin(), bound.end(), [](double e) { return e > 0; }))) {
        CORA_FAIL(Error::wrong_value, std::string(what) + " must hold a positive bound per " +
                                          "variable (" + std::to_string(n) + ")");
    }
}

/// The first branch: the initial set with y consistent with its center and errors 0.
Branch aux_start(const NonlinDASys &sys, const ReachProblem<> &problem) {
    const Zonotope &R0 = *problem.initial_set;
    const Tensor u_trans = priv_dae_input(problem, R0.center(), sys.input_dim(), 0);
    const Tensor u_star = problem.input_set ? problem.input_set->center() + u_trans : u_trans;
    const Tensor y0 =
        sys.consistent_initial_state(R0.center(), *problem.y0_guess, u_star).expand_dims(-1);
    return {R0, y0, R0.center().expand_dims(-1).zeros_like(), y0.zeros_like(), std::nullopt};
}


// The run -----------------------------------------------------------------------------------------

/// The run of the algorithm.
ReachSet<> aux_run(const DaeLinearizationSplit &self, const NonlinDASys &sys,
                   const ReachProblem<> &problem, const DaeDecomposition *decomposition) {
    self.check(sys, problem, decomposition);
    // 1. the options of a single step on the horizon
    const double dt = on_horizon(self, problem.t_final, problem.t_start).time_step;
    const DaeLinearization alg{.time_step = dt,
                               .taylor_terms = self.taylor_terms,
                               .zonotope_order = self.zonotope_order,
                               .tensor_order = self.tensor_order,
                               .error_order = self.error_order,
                               .intermediate_order = self.intermediate_order};
    // 2. the initial set
    ReachSet<> R;
    R.time_step = dt;
    R.time_point = {*problem.initial_set};
    R.time_point_times = {{problem.t_start, problem.t_start}};
    std::vector<Branch> now = {aux_start(sys, problem)};
    // 3. the steps, each over the sets of the step before
    const int steps = priv_num_steps(problem.t_final - problem.t_start, dt);
    for (int k = 0; k < steps; ++k) {
        SplitStep pass{sys, problem, alg, self, k, {}, {}, 0};
        for (const Branch &branch : now) {
            pass.run(branch);
        }
        const double t0 = problem.t_start + double(k) * dt;
        const double t1 = k + 1 == steps ? problem.t_final : problem.t_start + double(k + 1) * dt;
        for (const DaeStep &s : pass.done) {
            R.time_interval.push_back(s.time_interval);
            R.algebraic.push_back(s.algebraic);
            R.time_interval_times.push_back({t0, t1});
            R.time_point.push_back(s.time_point);
            R.time_point_times.push_back({t1, t1});
        }
        now = std::move(pass.next);
    }
    return R;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void DaeLinearizationSplit::check(const NonlinDASys &sys, const ReachProblem<> & /*problem*/,
                                  const DaeDecomposition *decomposition) const {
    // 1. the bounds and no decomposition
    if (decomposition != nullptr) {
        CORA_FAIL(Error::not_supported, "dae_linearization_split takes no decomposition");
    }
    // 2. a bound per variable
    aux_check_bound(max_error_x, sys.dim(), "max_error_x");
    aux_check_bound(max_error_y, sys.constraint_dim(), "max_error_y");
}

ReachSet<> DaeLinearizationSplit::run(const NonlinDASys &sys, const ReachProblem<> &problem,
                                      const DaeDecomposition *decomposition) const {
    // 1. the sets of the split steps
    return aux_run(*this, sys, problem, decomposition);
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
