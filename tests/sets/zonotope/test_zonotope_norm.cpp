// test_zonotope_norm - zonotope norm: an upper bound on the norm of the points

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@zonotope/norm_.m
// CORA: contSet/@interval/norm_.m
// CORA: contSet/@zonotope/private/priv_norm_exact.m
// CORA: contSet/@zonotope/private/priv_norm_ub.m
// PROPERTY: contSet/@zonotope/private/priv_norm_ub.m
// PROPERTY: contSet/@zonotope/norm_.m
// PROPERTY: contSet/@zonotope/private/priv_norm_exact.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Norm = Tensor::Norm;

/// Hand-computed: the interval enclosure of the zonotope is [0, 2] x [-3, 1], whose largest
/// magnitudes are (2, 3).
void norm_known(const std::string &b) {
    const Zonotope Z(vec({1.0, -1.0}), Tensor({{1.0, 0.0}, {0.0, 2.0}}));
    check(close(Z.norm(), std::vector<double>{std::sqrt(13.0)}, 1e-14),
          b + ": the 2-norm, by default");
    check(close(Z.norm(Norm::two, "ub"), Z.norm(), 0), b + ": 'ub' is the default mode");
    check(close(Z.norm(Norm::one), std::vector<double>{5}, 0), b + ": the 1-norm");
    check(close(Z.norm(Norm::inf), std::vector<double>{3}, 0), b + ": the inf-norm");
    const Zonotope batch = Zonotope::stack({Z, Z + vec({10.0, 0.0})});
    check(batch.norm(Norm::one).shape() == std::vector<int64_t>({2}),
          b + ": a batch gives one per member");
    check(close(batch.norm(Norm::one).slice(0, 1, 2).squeeze(0), std::vector<double>{15}, 0),
          b + ": member 2: the interval [10, 12] x [-3, 1]");
}

/// Stated property: no point of the zonotope has a larger norm, and the bound is attained by the
/// interval.
void norm_bounds_the_points(const std::string &b) {
    cora::Rng rng(15);
    const Zonotope Z = Zonotope::generate_random(rng, 3, std::nullopt, 4);
    const Tensor points = Z.rand_point(200, "extreme", rng).matrix_transpose(); // columns (3, 200)
    const std::vector<double> x = points.data();
    for (const Norm type : {Norm::one, Norm::two, Norm::inf}) {
        const double bound = Z.norm(type).item();
        for (int k = 0; k < 200; ++k) {
            double one = 0, two = 0, inf = 0;
            for (int i = 0; i < 3; ++i) {
                const double v = std::abs(x[i * 200 + k]);
                one += v, two += v * v, inf = std::max(inf, v);
            }
            const double value = type == Norm::one ? one : type == Norm::two ? std::sqrt(two) : inf;
            check(value <= bound + 1e-9, b + ": a point exceeds the bound");
        }
    }
}

/// CORA's test: the exact norm of a zonotope is the largest norm of a vertex, below the upper
/// bound; with a center too, and no point of the zonotope exceeds it.
void norm_exact(const std::string &b) {
    // 1. CORA's zonotope: the vertices are the 16 sign combinations of the generators
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{2.0, -4.0}, {5.0, -6.0}, {4.0, 2.0}, {3.0, 3.0}}));
    double best = 0.0;
    for (int mask = 0; mask < 16; ++mask) {
        double x = 0.0, y = 0.0;
        const double g[4][2] = {{2, -4}, {5, -6}, {4, 2}, {3, 3}};
        for (int j = 0; j < 4; ++j) {
            const double s = ((mask >> j) & 1) ? 1.0 : -1.0;
            x += s * g[j][0], y += s * g[j][1];
        }
        best = std::max(best, std::sqrt(x * x + y * y));
    }
    const double exact = Z.norm(Norm::two, "exact").item();
    check(std::abs(exact - best) <= 1e-12 * best, b + ": the largest vertex");
    check(exact <= Z.norm(Norm::two, "ub").item() + 1e-12, b + ": below the upper bound");
    // 2. a center: the maximizer is a point of the zonotope and no sampled point is farther
    cora::Rng rng(21);
    const Zonotope Y = Zonotope::generate_random(rng, 3, std::nullopt, 7);
    const Tensor x = Y.norm_maximizer();
    check(Y.contains(x, "exact", 1e-9).all(), b + ": the maximizer lies in the zonotope");
    const double value = Y.norm(Norm::two, "exact").item();
    check(std::abs(value - x.vector_norm(Tensor::Norm::two, -1).item()) <= 1e-12, b + ": its norm");
    const std::vector<double> sampled =
        Y.rand_point(300, "standard", rng).vector_norm(Tensor::Norm::two, -1).data();
    check(*std::max_element(sampled.begin(), sampled.end()) <= value + 1e-9,
          b + ": no point is farther");
}

/// The bound by the convex program: CORA's value, tight for orthogonal generators, between the
/// exact norm and sqrt(pi / 2) times it, also with a center and dependent generators.
void norm_convex_bound(const std::string &b) {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}));
    check(std::abs(Z.norm(Norm::two, "ub_convex").item() - std::sqrt(8.0)) < 1e-6,
          b + ": ub_convex, CORA's value");
    const Zonotope box(vec({3.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 3.0}}));
    check(std::abs(box.norm(Norm::two, "ub_convex").item() - 5.0) < 1e-6, b + ": a shifted box");
    check(Zonotope(vec({0.0, 0.0}), Tensor::zeros({0, 2})).norm(Norm::two, "ub_convex").item() == 0,
          b + ": the origin");
    // random zonotopes, some with more dimensions than generators
    cora::Rng rng(22);
    for (int k = 0; k < 8; ++k) {
        const Zonotope Y = Zonotope::generate_random(rng, 2 + k, std::nullopt, 3 + k % 4);
        const double exact = Y.norm(Norm::two, "exact").item();
        const double bound = Y.norm(Norm::two, "ub_convex").item();
        check(exact <= bound && bound <= exact * std::sqrt(std::acos(0.0)) * (1.0 + 1e-7),
              b + ": between the exact norm and sqrt(pi / 2) times it");
    }
}

/// The modes that do not take the input and an unknown type or mode are refused; with the checks
/// off the result is the same.
void norm_refuses() {
    cora::Rng rng30(1);
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}));
    check(test::raises([&] { Z.norm(Norm::one, "exact"); }, Error::not_supported),
          "norm: mode exact, 1-norm");
    check(
        test::raises(
            [&] { Zonotope::generate_random(rng30, 2, std::nullopt, 30).norm(Norm::two, "exact"); },
            Error::not_supported),
        "norm: mode exact, too many generators");
    check(test::raises([&] { Z.norm(Norm::one, "ub_convex"); }, Error::not_supported),
          "norm: mode ub_convex, 1-norm");
    check(test::raises([&] { Z.norm(Norm::two, "other"); }, Error::wrong_value),
          "norm: an unknown mode");
    const Tensor on = Z.norm();
    ChecksScope off(false);
    check(close(Z.norm(), on, 0), "norm: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        norm_known(b);
        norm_bounds_the_points(b);
        norm_exact(b);
        norm_convex_bound(b);
    });
    norm_refuses();
    return test::finish("zonotope norm");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
