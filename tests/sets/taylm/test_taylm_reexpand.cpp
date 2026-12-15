// test_taylm_reexpand - Taylm reexpand: a model restricted to a box of its variables
//
// The re-expanded model at b equals the model at mid + rad b for random polynomials, boxes and
// points b; the remainder stays. A box of another dimension or outside [-1, 1] is refused.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/reexpand.m
// PROPERTY: contSet/@taylm/reexpand.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "taylm_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. random cubic models on random boxes inside [-1, 1]^2
    Rng rng(17);
    const std::vector<Taylm> a =
        Taylm::from_interval(Interval(vec({-1.0, -1.0}), vec({1.0, 1.0})), 4);
    for (int k = 0; k < 20; ++k) {
        const std::vector<double> c = rng.uniform(6, -1.0, 1.0), u = rng.uniform(2, -1.0, 1.0),
                                  v = rng.uniform(2, -1.0, 1.0);
        const Taylm T = a[0].times(c[0])
                            .plus(a[1].power(2).times(c[1]))
                            .plus(a[0].times(a[1]).times(c[2]))
                            .plus(a[0].power(3).times(c[3]))
                            .plus(c[4]);
        const std::vector<double> lo = {std::min(u[0], v[0]), std::min(u[1], v[1])},
                                  hi = {std::max(u[0], v[0]), std::max(u[1], v[1])};
        const Taylm S = T.reexpand(Interval(vec(lo), vec(hi)));
        const std::vector<double> b = rng.uniform(2, -1.0, 1.0);
        const std::vector<double> x = {0.5 * (lo[0] + hi[0]) + 0.5 * (hi[0] - lo[0]) * b[0],
                                       0.5 * (lo[1] + hi[1]) + 0.5 * (hi[1] - lo[1]) * b[1]};
        check(close(test::taylm_value(S, b), test::taylm_value(T, x), 1e-12),
              "reexpand: the same values");
    }

    // 2. the remainder stays
    const Taylm R = a[0].plus(Taylm::from_range(-1.0, 1.0, 2, 4));
    check(R.reexpand(Interval(vec({0.0, 0.0}), vec({1.0, 1.0}))).remainder() == R.remainder(),
          "reexpand: the remainder stays");

    // 3. invalid inputs
    check(test::raises([&] { a[0].reexpand(Interval(vec({0.0}), vec({1.0}))); },
                       Error::dimension_mismatch),
          "reexpand: another dimension");
    check(test::raises([&] { a[0].reexpand(Interval(vec({0.0, 0.0}), vec({2.0, 1.0}))); },
                       Error::wrong_value),
          "reexpand: outside [-1, 1]");

    // 4. the checks off
    ChecksScope off(false);
    check(a[0].reexpand(Interval(vec({0.0, 0.0}), vec({1.0, 1.0}))).num_vars() == 2,
          "reexpand: valid with checks off");
    return test::finish("taylm reexpand");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
