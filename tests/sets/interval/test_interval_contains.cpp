// test_interval_contains - interval contains: a point in an interval

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@interval/contains_.m
// PROPERTY: contSet/@interval/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void contains_a_point(const std::string &b) {
    const Interval I(vec({0.0, -1.0}), vec({2.0, 1.0}));
    check(I.contains(vec({1.0, 0.0})), b + ": an inner point");
    check(I.contains(vec({0.0, 1.0})), b + ": a corner belongs to the interval");
    check(!I.contains(vec({2.1, 0.0})), b + ": past the upper bound");
    check(!I.contains(vec({1.0, -1.5})), b + ": below the lower bound");
}

/// Random intervals: sampled points are inside, points past one bound are outside.
void random_points_in_and_out(const std::string &b) {
    Rng rng(23);
    bool inside = true, outside = true;
    for (int trial = 0; trial < 50; ++trial) {
        std::vector<double> lo = rng.uniform(4, -10.0, 10.0), hi = lo, x = lo;
        for (std::size_t i = 0; i < 4; ++i) {
            hi[i] = lo[i] + rng.uniform(0.0, 3.0);
            x[i] = lo[i] + (hi[i] - lo[i]) * rng.uniform(0.0, 1.0);
        }
        const Interval I(vec(lo), vec(hi));
        inside = inside && I.contains(vec(x), 0.0).all();
        const std::size_t k = std::size_t(trial % 4);
        x[k] = trial % 2 == 0 ? hi[k] + rng.uniform(1e-6, 1.0) : lo[k] - rng.uniform(1e-6, 1.0);
        outside = outside && !I.contains(vec(x), 0.0).all();
    }
    check(inside, b + ": sampled points are contained");
    check(outside, b + ": points past a bound are not");
}

/// A point of the wrong dimension and a negative tol are refused; checks off, the same answer.
void checks_and_their_switch() {
    const Interval I = Interval(test::vec({0, -1}), test::vec({1, 1}));
    check(test::raises([&] { I.contains(test::vec({0, 0, 0})); }, Error::dimension_mismatch),
          "contains: a point of the wrong dimension");
    check(test::raises([&] { I.contains(test::vec({0, 0}), -1.0); }, Error::wrong_value),
          "contains: tol -1");
    const auto on = I.contains(test::vec({0.5, 0}));
    ChecksScope off(false);
    check(I.contains(test::vec({0.5, 0})) == on, "contains: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        contains_a_point(b);
        random_points_in_and_out(b);
    });
    checks_and_their_switch();
    return test::finish("interval contains");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
