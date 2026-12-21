// test_lin_error_bound_property - the error bookkeeping of the adaptive algorithm keeps its margin
//
// LinErrorBound splits the error margin emax between the reduction error and the accumulating and
// non-accumulating errors of the steps. On seeded random step schedules: the share of the
// reduction error is between 0 and emax (0 without input generators); the bounds of a step that
// closes the horizon leave nothing over, so errors that take all of their bounds end at exactly
// emax (the telescoping product of the shares of the time left), and errors that take a part of
// them never pass the linear bound or emax; the check accepts such a run and reports the
// violations that are put into it (an error above emax, a negative error, a non-accumulating
// error above its bound); a proposed step size never passes the largest allowed one; and a
// margin that is not positive or a horizon that is negative is refused.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/global/lin_error_bound

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_lin_error_bound.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A run of K steps over [0, t_final] with the errors a fraction of their bounds, and the errors of
/// the sets the check is given.
struct Run {
    LinErrorBound b;
    std::vector<double> RoutError, RoutTpError;
};

/// The bookkeeping of a random schedule: the steps are a random partition of the horizon, the
/// accumulating error of step k is `acc` of its bound, the non-accumulating `nonacc` of its bound.
Run schedule(Rng &rng, double emax, double t_final, double red_share, double acc, double nonacc) {
    Run run{LinErrorBound(emax, t_final), {}, {}};
    LinErrorBound &b = run.b;
    b.bound_red_max = red_share * emax;
    // 1. a random partition of the horizon into 3 to 8 steps
    const int K = 3 + int(rng.uniform(0.0, 5.99));
    std::vector<double> cut = rng.uniform(size_t(K), 0.2, 1.0);
    double total = 0;
    for (const double c : cut) {
        total += c;
    }
    double t = 0;
    for (int k = 0; k < K; ++k) {
        const double dt = k + 1 == K ? t_final - t : t_final * cut[size_t(k)] / total;
        // 2. the bounds of the step, then its errors as a fraction of them
        b.next_bounds(dt, t, k, 0);
        b.step_acc.push_back({acc * b.bound_acc[size_t(k)][0]});
        b.seq_nonacc.push_back({nonacc * b.bound_rem[size_t(k)][0]});
        b.step_red.push_back(b.bound_red[size_t(k)][0]);
        b.idv_pu_tkplus1.push_back({b.step_acc[size_t(k)][0]});
        b.accumulate_errors(k, 0);
        // 3. the errors of the sets of the step
        double full = 0, tp = 0;
        b.full_errors(k, full, tp);
        run.RoutError.push_back(full);
        run.RoutTpError.push_back(tp);
        t += dt;
    }
    return run;
}

/// The share of the margin that the reduction error may take, from a random stable system.
void reduction_share_is_a_share(Rng &rng) {
    for (int rep = 0; rep < 8; ++rep) {
        const int64_t n = 2 + rep % 3, m = 1 + rep % 2;
        const LinearSys sys = LinearSys::generate_random(rng, n, 1, 1);
        const Tensor GU = Tensor::from_data(rng.uniform(size_t(n * m), -1.0, 1.0), {n, m});
        for (const double emax : {0.01, 0.5, 20.0}) {
            LinErrorBound b(emax, 2.0);
            b.compute_error_bound_reduction(sys.A(), GU);
            check(b.bound_red_max >= 0 && b.bound_red_max <= emax,
                  "the share of the reduction error is between 0 and emax");
            LinErrorBound none(emax, 2.0);
            none.compute_error_bound_reduction(sys.A(), GU * 0.0);
            check(none.bound_red_max == 0.0, "no input generators, no reduction error");
        }
    }
}

/// Errors at their bounds end at emax, errors below them stay below the linear bound and emax.
void margin_is_kept(Rng &rng) {
    for (int rep = 0; rep < 10; ++rep) {
        const double emax = rng.uniform(0.01, 2.0), t_final = rng.uniform(0.5, 5.0);
        const double share = rng.uniform(0.0, 0.5);
        // 1. the whole accumulating bound taken: the margin ends exactly at emax
        Run full = schedule(rng, emax, t_final, share, 1.0, 0.0);
        check(std::abs(full.b.cum_acc.back() + full.b.cum_red.back() - emax) <= 1e-12 * (1 + emax),
              "the accumulating and the reduction errors at their bounds end at emax");
        // 2. a part of it: the sums stay below the margin, the check accepts the run
        Run part = schedule(rng, emax, t_final, share, 0.8, 0.5);
        bool internal = false;
        check(part.b.cum_acc.back() <= emax - part.b.bound_red_max + 1e-12 &&
                  part.b.check_errors(part.RoutError, part.RoutTpError, internal) && internal,
              "errors below their bounds respect the margin");
        // 3. violations are reported
        Run over = schedule(rng, emax, t_final, share, 0.8, 0.5);
        over.RoutError[1] = emax * 1.5;
        check(!over.b.check_errors(over.RoutError, over.RoutTpError, internal),
              "an error above emax is reported");
        Run negative = schedule(rng, emax, t_final, share, 0.8, 0.5);
        negative.b.step_acc[1][0] = -1e-3;
        check(!negative.b.check_errors(negative.RoutError, negative.RoutTpError, internal),
              "a negative error is reported");
        Run beyond = schedule(rng, emax, t_final, share, 0.8, 0.5);
        beyond.b.seq_nonacc[2][0] = 2 * beyond.b.bound_rem[2][0];
        beyond.b.check_errors(beyond.RoutError, beyond.RoutTpError, internal);
        check(!internal, "a non-accumulating error above its bound is reported");
    }
}

/// The bracket of the step size stays ordered, and the step size that bisection proposes stays
/// within the largest allowed one.
void proposals_are_bounded(Rng &rng) {
    for (int rep = 0; rep < 10; ++rep) {
        const double emax = rng.uniform(0.01, 2.0), t_final = rng.uniform(0.5, 5.0);
        Run run = schedule(rng, emax, t_final, 0.2, 0.9, 0.5);
        LinErrorBound &b = run.b;
        const size_t k = b.time_steps.size() - 1;
        const double dt = b.time_steps[k][0], t = t_final - dt;
        // 1. the first trial of the last step brackets the step size from above
        b.bound_acc_ok.assign(k + 1, std::vector<char>(1, 1));
        b.bound_nonacc_ok.assign(k + 1, std::vector<char>(1, 1));
        b.use_approx_fun = false;
        b.update_bisection(int(k), 0, true, dt);
        // 2. a second trial of half the step size, with errors a share of the first ones
        b.next_bounds(dt / 2, t, int(k), 1);
        b.step_acc[k].push_back(0.4 * b.step_acc[k][0]);
        b.seq_nonacc[k].push_back(0.4 * b.seq_nonacc[k][0]);
        b.idv_pu_tkplus1[k].push_back(b.step_acc[k][1]);
        b.bound_acc_ok[k].push_back(1);
        b.bound_nonacc_ok[k].push_back(1);
        b.update_bisection(int(k), 1, true, dt / 2);
        check(b.bisect_lb_time_step_acc <= b.bisect_ub_time_step_acc &&
                  b.bisect_lb_time_step_nonacc <= b.bisect_ub_time_step_nonacc,
              "the bracket of the step size is ordered");
        // 3. the proposal of the next trial is no larger than the largest allowed step
        const double largest = 0.1 * t_final;
        const double proposed =
            b.estimate_time_step_size(t, int(k), 1, true, dt / 2, largest, true);
        check(proposed <= largest, "the proposed step size is within the largest allowed one");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    reduction_share_is_a_share(rng);
    margin_is_kept(rng);
    proposals_are_bounded(rng);
    // a margin that is not positive or a horizon that is negative is refused
    for (const double bad : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN()}) {
        check(test::raises([&] { LinErrorBound(bad, 1.0); }, Error::wrong_value),
              "the margin must be positive");
    }
    check(test::raises([] { LinErrorBound(0.1, -1.0); }, Error::wrong_value),
          "the horizon must not be negative");
    return test::finish("lin_error_bound property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
