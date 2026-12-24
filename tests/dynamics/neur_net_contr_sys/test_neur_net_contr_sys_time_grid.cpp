// test_neur_net_contr_sys_time_grid - the times of the control periods

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// PROPERTY: coracpp/neurNetContrSys/time_grid
// PROPERTY: coracpp/neurNetContrSys/time_grid

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "dynamics/neur_net_contr_sys/private/priv_time_grid.h"
#include "global/exact_time.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Random spans and step sizes: from t0 to t1 in steps of h, the last one no longer than h.
void the_times_cover_the_span() {
    Rng rng(47);
    bool good = true;
    for (int trial = 0; trial < 100; ++trial) {
        const double t0 = rng.uniform(-1.0, 1.0), t1 = t0 + rng.uniform(0.1, 2.0),
                     h = rng.uniform(0.01, 0.5);
        const std::vector<double> t = dynamics::priv_time_grid(t0, t1, h);
        good = good && t.front() == t0 && t.back() == t1;
        // every step is positive and at most h
        for (std::size_t i = 0; i + 1 < t.size(); ++i) {
            good = good && t[i + 1] > t[i] && t[i + 1] - t[i] <= h * (1 + 1e-9);
        }
    }
    check(good, "the times cover the span in steps of at most h");
}

/// The closed loop's step sizes: positive, at most about h, and their sums exactly the period and
/// the horizon.
void the_steps_add_up_exactly() {
    Rng rng(48);
    bool good = true;
    for (int trial = 0; trial < 2000; ++trial) {
        const double dt = trial % 2 == 0 ? std::round(rng.uniform(1.0, 100.0)) / 100
                                         : rng.uniform(0.01, 1.0),
                     h = dt * rng.uniform(0.05, 1.2), t_final = dt * rng.uniform(0.5, 30.0);
        const dynamics::PeriodSteps grid = dynamics::priv_period_steps(dt, t_final, h);
        ExactTime period, total;
        for (const double s : grid.step) {
            good = good && s > 0 && s <= h * (1 + 1e-9);
            period = period + s;
        }
        for (std::int64_t p = 0; p < grid.whole; ++p) {
            total = total + period;
        }
        for (const double s : grid.rest) {
            good = good && s > 0;
            total = total + s;
        }
        good = good && period <= ExactTime(dt) && ExactTime(dt) <= period &&
               total <= ExactTime(t_final) && ExactTime(t_final) <= total;
    }
    check(good, "the step sizes add up to the period and to the horizon exactly");
    // the case of two steps over a length just above 2 h
    const std::vector<double> sizes = dynamics::priv_exact_steps(2.0 + 1e-10, 1.0);
    check(sizes.size() == 3 && sizes[0] + sizes[1] + sizes[2] == 2.0 + 1e-10, "just above 2 h");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    the_times_cover_the_span();
    the_steps_add_up_exactly();
    return test::finish("neurNetContrSys time grid");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
