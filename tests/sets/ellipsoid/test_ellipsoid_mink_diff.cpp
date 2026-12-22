// test_ellipsoid_mink_diff - Ellipsoid mink_diff: vector, points, nesting, nearly equal shapes
//
// Also the refused general case. For nearly equal shapes the outer difference is never too small
// and the inner one never too large.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/minkDiff.m
// PROPERTY: contSet/@ellipsoid/minkDiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h" // IWYU pragma: keep
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "ellipsoid_testing.h" // IWYU pragma: keep
#include "testing.h"

#include "cora/sets/fullspace/fullspace.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed: the shift, two points, a point minuend, a point S2, a smaller minuend, equal
/// shapes.
void mink_diff_known(const std::string &b) {
    const Ellipsoid E(vec({1.0, 2.0}), Tensor({{4.0, 0.0}, {0.0, 1.0}}));
    check(close(E.mink_diff(vec({1.0, 1.0})).q(), {0, 1}, 0), b + ": a vector");
    const Ellipsoid point(vec({1.0, 1.0}), Tensor::zeros({2, 2})),
        other(vec({0.0, 1.0}), Tensor::zeros({2, 2}));
    check(close(point.mink_diff(other).q(), {1, 0}, 0) &&
              point.mink_diff(other).Q().abs().max().item() == 0,
          b + ": two points");
    check(point.mink_diff(E).is_empty(), b + ": a point minuend of a proper S2 is empty");
    check(close(E.mink_diff(point).q(), {0, 1}, 0) && close(E.mink_diff(point).Q(), E.Q(), 0),
          b + ": a point S2");
    check(E.mink_diff(Ellipsoid(Tensor::eye(2) * 9.0)).is_empty(),
          b + ": a larger subtrahend is empty");
    check(E.mink_diff(E).Q().abs().max().item() == 0 && close(E.mink_diff(E).q(), {0, 0}, 0),
          b + ": E - E is the point 0");
    const ContSet &S = E;
    check(S.mink_diff(E).is<Ellipsoid>() && S.mink_diff(Ellipsoid::empty(2)).is<Fullspace>(),
          b + ": the generic entry");
}

/// A smaller proper subtrahend needs directions of the partition; other types and classes are
/// refused.
void checks_and_their_switch() {
    const Ellipsoid E(vec({1.0, 2.0}), Tensor({{4.0, 0.0}, {0.0, 1.0}}));
    const Ellipsoid small(vec({0.0, 0.0}), Tensor::eye(2) * 0.25);
    check(!E.mink_diff(small).is_empty(), "mink_diff: the default directions");
    check(test::raises([&] { E.mink_diff(vec({1.0})); }, Error::dimension_mismatch),
          "mink_diff: vector");
    check(test::raises([&] { E.mink_diff(Ellipsoid(Tensor::eye(3))); }, Error::dimension_mismatch),
          "mink_diff: dimension");
    const ContSet &S = E;
    check(test::raises([&] { S.mink_diff(small, "best"); }, Error::wrong_value),
          "mink_diff: method");
    check(test::raises([&] { S.mink_diff(Fullspace(2)); }, Error::noops), "mink_diff: class");
    ChecksScope off(false);
    check(E.mink_diff(vec({0.0, 0.0})).dim() == 2, "mink_diff: works with the checks off");
}

/// The support radius sqrt(l' Q l) of the shape Q in the direction l (n).
double radius(const Tensor &Q, const Tensor &l) {
    const Tensor c = l.expand_dims(-1);
    return std::sqrt(std::max(c.matrix_transpose().matmul(Q).matmul(c).item(), 0.0));
}

/// The outer difference holds h1 - h2 in every direction l (l' (Q1 - Q2) l / (h1 + h2), which
/// bounds the difference's support and equals it for homothetic shapes) and the inner one stays
/// below it, up to the rounding of the shapes; for homothetic shapes both are that large.
void mink_diff_sound(const Ellipsoid &E1, const Ellipsoid &E2, bool homothetic,
                     const std::string &what, const Tensor &directions) {
    const Ellipsoid outer = E1.mink_diff(E2, "outer"), inner = E1.mink_diff(E2, "inner");
    const Tensor D = E1.Q() - E2.Q();
    const double eps = 0x1p-52;
    bool holds = true, stays = true, tight = true;
    // the support radii in unit directions l, gap = h1 - h2 without cancellation
    for (int k = 0; k < 40; ++k) {
        const Tensor v = directions.slice(0, k, k + 1).reshape({E1.dim()});
        const Tensor l = v / v.vector_norm(Tensor::Norm::two, -1).item();
        const Tensor c = l.expand_dims(-1);
        const double h1 = radius(E1.Q(), l), h2 = radius(E2.Q(), l);
        const double gap = c.matrix_transpose().matmul(D).matmul(c).item() / (h1 + h2);
        const double slack = 100.0 * eps * h1 + 1e-6 * std::abs(gap);
        const double out = radius(outer.Q(), l), in = radius(inner.Q(), l);
        holds = holds && out >= in - slack && (!homothetic || out >= gap - slack);
        stays = stays && in <= std::max(gap, 0.0) + slack;
        tight = tight && (!homothetic ||
                          (out <= 1.001 * std::max(gap, 0.0) + slack && in >= 0.999 * gap - slack));
    }
    check(holds, what + ": the outer difference is not too small");
    check(stays, what + ": the inner difference is not too large");
    check(tight, what + ": both are tight for homothetic shapes");
}

/// Nearly equal shapes, from 1e-16 to 1e-3 apart: (1 + e) Q2 and Q2 + e P.
void mink_diff_nearly_equal() {
    Rng rng(641);
    // uniform numbers in [-1, 1] of a matrix shape
    const auto random = [&rng](int64_t rows, int64_t cols) {
        return Tensor::from_data(rng.uniform(std::size_t(rows * cols), -1.0, 1.0), {rows, cols});
    };
    for (const int64_t n : {1, 2, 3, 5}) {
        const Tensor A = random(n, n), B = random(n, n);
        const Tensor Q2 = A.matmul(A.matrix_transpose()) + Tensor::eye(n) * 0.5;
        const Tensor P = B.matmul(B.matrix_transpose()) + Tensor::eye(n) * 0.5;
        for (const double e : {1e-16, 4e-16, 1.4e-14, 1e-12, 5e-10, 1e-8, 9e-7, 1e-5, 1e-3}) {
            const std::string what = "n " + std::to_string(n) + ", e " + std::to_string(e);
            mink_diff_sound(Ellipsoid(Q2 * (1.0 + e)), Ellipsoid(Q2), true, what, random(40, n));
            if (e <= 1e-7) {
                mink_diff_sound(Ellipsoid(Q2 + P * e), Ellipsoid(Q2), false, what + ", another P",
                                random(40, n));
            }
            // the round ones: the radius of (1 + e) I - I is sqrt(1 + e) - 1 of the stored 1 + e
            const Tensor I = Tensor::eye(n);
            const double d = (1.0 + e) - 1.0, exact = d / (std::sqrt(1.0 + d) + 1.0);
            const double r = std::sqrt(Ellipsoid(I * (1.0 + e))
                                           .mink_diff(Ellipsoid(I))
                                           .Q()
                                           .slice(0, 0, 1)
                                           .slice(1, 0, 1)
                                           .item());
            check(r >= exact * (1.0 - 1e-9) && r <= exact * 1.001 + 1e-15,
                  what + ": the radius of round shapes");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { mink_diff_known(b); });
    checks_and_their_switch();
    mink_diff_nearly_equal();
    return test::finish("ellipsoid mink_diff");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
