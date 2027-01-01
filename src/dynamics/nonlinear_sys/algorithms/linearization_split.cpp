// linearization_split - the algorithm "linearization_split" of NonlinearSys::reach
//
// A step of linearization per set; where the error of a set exceeds max_error, the set is halved
// along a dimension and each half takes the step from the start of the step, with the error 0 [1].
// The dimension is the one whose lower half has the smallest largest error over max_error.
//
// Syntax:
//           ReachSet<> R = alg.run(sys, problem);
//
// Inputs:
//           sys - a nonlinear system
//           problem - initial_set (a zonotope), input_set and t_final
//
// Outputs:
//           R - the sets, per step time all halves; time_point_times and time_interval_times
//
// See also: linearization_split.h
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of nonlinear systems with
//        uncertain parameters using conservative linearization", CDC 2008.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/linReach.m
// CORA: contDynamics/@nonlinearSys/initReach.m
// CORA: contDynamics/@contDynamics/private/priv_select.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/linearization_split.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "global/horizon_step.h"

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
// The branches ------------------------------------------------------------------------------------

/// A set at a step time with the linearization error of the step before (n, 1).
struct Branch {
    Zonotope R;
    Tensor error;
    bool fresh; ///< the initial set, which is not reduced
};

/// The largest error of the step over max_error.
double aux_ratio(const Tensor &error, const std::vector<double> &max_error) {
    const std::vector<double> e = error.data();
    double worst = 0;
    for (std::size_t i = 0; i < max_error.size(); ++i) {
        worst = std::max(worst, e[i] / max_error[i]);
    }
    return worst;
}

/// The dimension whose lower half takes the step with the least error over max_error.
int64_t aux_split_dimension(const NonlinearSys &sys, const Zonotope &R,
                            const std::optional<Zonotope> &U, const Linearization &lin,
                            const std::vector<double> &max_error) {
    const Tensor zero = R.center().expand_dims(-1).zeros_like();
    int64_t best = 0;
    double least = std::numeric_limits<double>::infinity();
    for (int64_t d = 0; d < sys.dim(); ++d) {
        const Zonotope half = R.split(d).first;
        const double ratio = aux_ratio(priv_lin_reach(sys, half, zero, U, lin).error, max_error);
        if (ratio < least) {
            least = ratio;
            best = d;
        }
    }
    return best;
}


// The steps ---------------------------------------------------------------------------------------

/// The steps of one step time: every branch steps, split where its error is too large.
struct SplitStep {
    const NonlinearSys &sys;
    const std::optional<Zonotope> &U;
    const Linearization &lin;
    const std::vector<double> &max_error;
    int max_sets;
    std::vector<Branch> next;
    std::vector<Zonotope> over;
    int splits = 0; ///< the sets added by splitting in this step time

    /// Steps the branch, recursively over its halves.
    void run(const Branch &branch) {
        NonlinearStep step = priv_lin_reach(sys, branch.R, branch.error, U, lin);
        if (aux_ratio(step.error, max_error) <= 1.0) {
            if (!branch.fresh) {
                step.time_point = step.time_point.reduce(lin.zonotope_order);
                step.time_interval = step.time_interval.reduce(lin.zonotope_order);
            }
            step = priv_finite_step(std::move(step));
            next.push_back({step.time_point, step.error, false});
            over.push_back(step.time_interval);
            return;
        }
        // a split adds a set; one that never succeeds must end too
        if (std::ssize(next) + ++splits >= max_sets) {
            CORA_FAIL(Error::reach_set_explosion,
                      "more than max_sets sets; max_error may be too small");
        }
        const int64_t d = aux_split_dimension(sys, branch.R, U, lin, max_error);
        const auto [lower, upper] = branch.R.split(d);
        const Tensor zero = lower.center().expand_dims(-1).zeros_like();
        run({lower, zero, branch.fresh});
        run({upper, zero, branch.fresh});
    }
};

/// The run of the algorithm.
ReachSet<> aux_run(const LinearizationSplit &self, const NonlinearSys &sys,
                   const ReachProblem<> &problem) {
    // 1. the bounds, one per state
    if (std::ssize(self.max_error) != sys.dim() ||
        !std::all_of(self.max_error.begin(), self.max_error.end(),
                     [](double e) { return e > 0; })) {
        CORA_FAIL(Error::wrong_value, "self.max_error must hold a positive bound per state (" +
                                          std::to_string(sys.dim()) + ")");
    }
    const double dt = on_horizon(self, problem.t_final).time_step;
    const Linearization lin{.time_step = dt,
                            .taylor_terms = self.taylor_terms,
                            .zonotope_order = self.zonotope_order,
                            .tensor_order = self.tensor_order,
                            .error_order = self.error_order,
                            .intermediate_order = self.intermediate_order};
    // 2. the initial set
    const Zonotope &X0 = *problem.initial_set;
    ReachSet<> R;
    R.time_step = dt;
    R.time_point = {X0};
    R.time_point_times = {{0.0, 0.0}};
    std::vector<Branch> now = {{X0, X0.center().expand_dims(-1).zeros_like(), true}};
    // 3. the steps, each over the sets of the step before
    const int steps = priv_num_steps(problem.t_final, dt);
    for (int k = 0; k < steps; ++k) {
        SplitStep step{sys, problem.input_set, lin, self.max_error, self.max_sets, {}, {}, 0};
        for (const Branch &branch : now) {
            step.run(branch);
        }
        const double t0 = double(k) * dt;
        const double t1 = k + 1 == steps ? problem.t_final : double(k + 1) * dt;
        for (std::size_t i = 0; i < step.next.size(); ++i) {
            R.time_interval.push_back(step.over[i]);
            R.time_interval_times.push_back({t0, t1});
            R.time_point.push_back(step.next[i].R);
            R.time_point_times.push_back({t1, t1});
        }
        now = std::move(step.next);
    }
    return R;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> LinearizationSplit::run(const NonlinearSys &sys, const ReachProblem<> &problem) const {
    // 1. the sets of the split steps
    return aux_run(*this, sys, problem);
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
