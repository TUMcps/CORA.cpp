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
#include "testing.h"

#include <cstddef>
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

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    the_times_cover_the_span();
    return test::finish("neurNetContrSys time grid");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
