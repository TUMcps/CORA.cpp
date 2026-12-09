// test_interval_support_function - interval support_function: the best corner of the interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@interval/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The support of an interval along `d` is the best corner, `Σ max(d_i lo_i, d_i hi_i)`.
void support_function_matches_the_corners(const std::string &b) {
    cora::Rng rng(1);
    for (const int n : {1, 2, 4}) {
        const Interval I = Interval::generate_random(rng, n);
        const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
        for (int k = 0; k < 5; ++k) {
            std::vector<double> d(n);
            rng.normal(d.data(), d.size(), 1.0);
            double want = 0.0;
            for (int i = 0; i < n; ++i) {
                want += std::max(d[i] * lo[i], d[i] * hi[i]);
            }
            check(close(I.support_function(test::vec(d)).data()[0], want, 1e-12),
                  b + ": support_function in " + std::to_string(n) + "d");
        }
    }
}

/// An interval with an infinite bound: only the bound that counts enters, a zero direction in an
/// unbounded coordinate adds nothing (#470); a bounded member of a batch keeps its value.
void support_function_of_unbounded_boxes(const std::string &b) {
    const double kInf = std::numeric_limits<double>::infinity();
    const Interval one(vec({0.0, 0.0}), vec({kInf, 1.0}));
    check(test::support(one, {0, 1}) == 1.0, b + ": [0, inf] x [0, 1] in direction (0, 1)");
    check(test::support(one, {1, 0}) == kInf, b + ": one infinite bound, direction 1");
    check(test::support(one, {-1, 0}) == 0.0, b + ": one infinite bound, direction -1");
    check(test::support(one, {-1, 2}) == 2.0, b + ": one infinite bound, a mixed direction");
    const Interval two(vec({-kInf, 0.0}), vec({kInf, 1.0}));
    check(test::support(two, {0, -3}) == 0.0 && test::support(two, {0, 3}) == 3.0,
          b + ": two infinite bounds, a zero in the unbounded coordinate");
    check(test::support(two, {1, 1}) == kInf && test::support(two, {-1, 0}) == kInf,
          b + ": two infinite bounds, the direction reaches the infinite bound");
    const Interval bounded(vec({1.0, -2.0}), vec({4.0, 3.0}));
    const Tensor rho = Interval::stack({bounded, one, two, bounded}).support_function(vec({0, 1}));
    check(rho.data() == std::vector<double>({test::support(bounded, {0, 1}), 1.0, 1.0,
                                             test::support(bounded, {0, 1})}),
          b + ": a mixed batch keeps the bounded members");
}

/// A direction of the wrong dimension is refused; with the checks off the value is the same.
void checks_and_their_switch() {
    const Interval Z = Interval(test::vec({0, -1}), test::vec({1, 1}));
    check(
        test::raises([&] { Z.support_function(test::vec({1, 0, 0})); }, Error::dimension_mismatch),
        "support_function: a direction of the wrong dimension");
    const double on = test::support(Z, {1, 0});
    ChecksScope off(false);
    check(test::close(test::support(Z, {1, 0}), on, 0),
          "support_function: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        support_function_matches_the_corners(b);
        support_function_of_unbounded_boxes(b);
    });
    checks_and_their_switch();
    return test::finish("interval support_function");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
