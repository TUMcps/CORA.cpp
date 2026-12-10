// test_interval_rand_point - interval rand_point: points uniform in the interval

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Random points fill the interval: all inside, close to every side, centred.
void rand_point_samples_the_box(const std::string &b) {
    cora::Rng rng(4);
    const int n = 3, N = 2000;
    const Interval I = Interval::generate_random(rng, n);
    const Tensor P = I.rand_point(N, rng);
    check(P.shape() == std::vector<int64_t>({N, n}), b + ": rand_point shape");
    // the points as CORA's columns (n, N), row-major
    const std::vector<double> points = P.matrix_transpose().data(), lo = I.inf().data(),
                              hi = I.sup().data();
    bool inside = true;
    for (int i = 0; i < n; ++i) {
        double smallest = 1e300, largest = -1e300, mean = 0.0;
        for (int j = 0; j < N; ++j) {
            const double x = points[i * N + j];
            inside &= x >= lo[i] && x <= hi[i];
            smallest = std::min(smallest, x);
            largest = std::max(largest, x);
            mean += x / N;
        }
        const double width = hi[i] - lo[i];
        check(smallest - lo[i] < 0.02 * width + 1e-12 && hi[i] - largest < 0.02 * width + 1e-12,
              b + ": the points miss a side of the interval");
        // the points are centred
        check(std::abs(mean - (lo[i] + hi[i]) / 2) < 0.05 * width + 1e-12,
              b + ": the points are not centred");
    }
    check(inside, b + ": a random point left the interval");
}

/// A negative number of points is refused; with the checks off the draw is the same.
void checks_and_their_switch() {
    const Interval S = Interval(test::vec({0, -1}), test::vec({1, 1}));
    cora::Rng rng(3), again(3);
    check(test::raises([&] { S.rand_point(-1, rng); }, Error::wrong_value),
          "rand_point: num_samples = -1");
    const Tensor on = S.rand_point(4, rng);
    ChecksScope off(false);
    check(test::close(S.rand_point(4, again), on, 0), "rand_point: the same with the checks off");
}

/// Without a count there is one point, without a generator those of a fresh Rng(kSeed).
void count_and_generator_are_optional() {
    const Interval S = Interval(test::vec({0, -1}), test::vec({1, 1}));
    cora::Rng fresh(kSeed);
    check(S.rand_point().shape() == std::vector<int64_t>({1, 2}), "rand_point(): one point");
    check(test::close(S.rand_point(5), S.rand_point(5, fresh), 0),
          "rand_point(5): a fresh Rng(kSeed)");
    check(test::close(S.rand_point(5), S.rand_point(5), 0), "rand_point(5): the same at each call");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { rand_point_samples_the_box(b); });
    checks_and_their_switch();
    count_and_generator_are_optional();
    return test::finish("interval rand_point");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
