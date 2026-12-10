// test_zonotope_rand_point - zonotope rand_point: standard points in the set, extreme points at its
//
// corners

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Adrian Kulmburg, Severin Prenitzer
// CORA: contSet/@zonotope/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::random_direction;
using test::support;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

double dot_column(const std::vector<double> &points, int n, int N, int j,
                  const std::vector<double> &d) {
    double v = 0.0;
    for (int i = 0; i < n; ++i) {
        v += d[i] * points[i * N + j];
    }
    return v;
}

/// Random points lie in the set, spread over it, and centre on it.
void rand_point_samples_the_set(const std::string &b) {
    cora::Rng rng(8);
    const int n = 3, m = 4, N = 3000;
    const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, m);
    const Tensor P = Z.rand_point(N, rng);
    check(P.shape() == std::vector<int64_t>({N, n}), b + ": rand_point shape");
    // the points as CORA's columns (n, N), row-major
    const std::vector<double> points = P.matrix_transpose().data(), c = Z.center().data();

    double worst_excess = -1e9, reached = 1e9;
    for (int k = 0; k < 20; ++k) {
        const std::vector<double> d = random_direction(rng, n);
        const double rho = support(Z, d);
        double best = -1e300, centre = 0.0;
        for (int i = 0; i < n; ++i) {
            centre += d[i] * c[i];
        }
        for (int j = 0; j < N; ++j) {
            best = std::max(best, dot_column(points, n, N, j, d));
        }
        worst_excess = std::max(worst_excess, best - rho);
        reached = std::min(reached, (best - centre) / (rho - centre));
    }
    check(worst_excess <= 1e-10, b + ": a random point left the set");
    check(reached > 0.6, b + ": the points do not fill the set");

    std::vector<double> mean(n, 0.0);
    // the points are centred
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < N; ++j) {
            mean[i] += points[i * N + j] / N;
        }
        check(std::abs(mean[i] - c[i]) < 0.12, b + ": the points are not centred on the set");
    }
    check(!close(Z.rand_point(N, rng), P), b + ": successive draws differ");
    cora::Rng again(8);
    Zonotope::generate_random(again, n, std::nullopt, m);
    check(close(Z.rand_point(N, again), P), b + ": the same seed gives the same points");
}

/// Extreme points are corners of the generator cube: `c + G b` with every `b_j = ±1`.
void extreme_points_are_corners(const std::string &b) {
    cora::Rng rng(9);
    const int n = 3, m = 4, N = 40;
    const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, m);
    const std::vector<double> points = Z.rand_point(N, "extreme", rng).matrix_transpose().data();
    const std::vector<double> c = Z.center().data(), G = Z.generators().data();
    double worst = 0.0;
    for (int j = 0; j < N; ++j) {
        double nearest = 1e300;
        for (int corner = 0; corner < (1 << m); ++corner) {
            double dist = 0.0;
            for (int i = 0; i < n; ++i) {
                double x = c[i];
                for (int k = 0; k < m; ++k) {
                    x += G[k * n + i] * ((corner >> k & 1) ? 1.0 : -1.0);
                }
                dist += std::abs(points[i * N + j] - x);
            }
            nearest = std::min(nearest, dist);
        }
        worst = std::max(worst, nearest);
    }
    // an extreme point is a corner
    check(worst < 1e-10, b + ": an extreme point is not a corner");
}

/// A negative number of points is refused; with the checks off the draw is the same.
void checks_and_their_switch() {
    const Zonotope S = Zonotope(Tensor({1.0, 0.0}), Tensor({{0.5, 0.0}, {0.0, 0.5}}));
    cora::Rng rng(3), again(3);
    check(test::raises([&] { S.rand_point(-1, rng); }, Error::wrong_value),
          "rand_point: num_samples = -1");
    const Tensor on = S.rand_point(4, rng);
    ChecksScope off(false);
    check(test::close(S.rand_point(4, again), on, 0), "rand_point: the same with the checks off");
}

/// The count defaults to one point, and without a generator the points are those of a fresh
/// Rng(kSeed): the same at each call, as with that generator given.
void count_and_generator_are_optional() {
    const Zonotope S = Zonotope(Tensor({1.0, 0.0}), Tensor({{0.5, 0.0}, {0.0, 0.5}}));
    check(S.rand_point().shape() == std::vector<int64_t>({1, 2}), "rand_point(): one point");
    cora::Rng fresh(kSeed), fresh_extreme(kSeed);
    check(test::close(S.rand_point(6), S.rand_point(6, fresh), 0),
          "rand_point(6): a fresh Rng(kSeed)");
    check(test::close(S.rand_point(6), S.rand_point(6), 0), "rand_point(6): the same at each call");
    check(test::close(S.rand_point(6, "extreme"), S.rand_point(6, "extreme", fresh_extreme), 0),
          "rand_point(6, type): a fresh Rng(kSeed)");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        rand_point_samples_the_set(b);
        extreme_points_are_corners(b);
    });
    checks_and_their_switch();
    count_and_generator_are_optional();
    return test::finish("zonotope rand_point");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
