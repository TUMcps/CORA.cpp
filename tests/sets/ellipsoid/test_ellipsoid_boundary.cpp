// test_ellipsoid_boundary - Ellipsoid::boundary
//
// Hand cases: the unit circle in four points, a segment, a point. The stated properties on random
// ellipsoids (also degenerate ones): every point has the ellipsoid norm 1 and is the support point
// of its direction.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/private/priv_boundary.m
// PROPERTY: contSet/@ellipsoid/private/priv_boundary.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "ellipsoid_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The unit circle in four points, a segment and a point.
void boundary_hand_cases(const std::string &b) {
    const auto [Y, L] = Ellipsoid(Tensor::eye(2)).boundary(4);
    const double r = std::sqrt(0.5);
    check(close(Y, Tensor({{r, r}, {-r, r}, {-r, -r}, {r, -r}}), 1e-12) && close(L, Y, 1e-12),
          b + ": the unit circle, N = 4");
    const auto [S, SL] = Ellipsoid(vec({1.0, 2.0}), Tensor({{4.0, 0.0}, {0.0, 0.0}})).boundary(4);
    bool ends = close(S.slice(1, 1, 2), Tensor({{2.0}, {2.0}, {2.0}, {2.0}}), 1e-12);
    for (const double x : S.slice(1, 0, 1).data()) {
        ends = ends && (std::abs(x - 3.0) < 1e-12 || std::abs(x + 1.0) < 1e-12);
    }
    check(ends, b + ": a segment: the points are its ends");
    const auto [P, PL] = Ellipsoid(vec({1.0, 2.0}), Tensor::zeros({2, 2})).boundary(3);
    check(close(P, Tensor({{1.0, 2.0}, {1.0, 2.0}, {1.0, 2.0}}), 0) &&
              close(PL, Tensor::zeros({3, 2}), 0),
          b + ": a point: its center");
    const auto [I, IL] = Ellipsoid(Tensor({{4.0}})).boundary(4);
    check(close(I.abs(), Tensor({{2.0}, {2.0}, {2.0}, {2.0}}), 1e-12),
          b + ": an interval: its ends");
}

/// The points lie on the boundary and support their directions.
void boundary_property(const std::string &b) {
    Rng rng(9);
    for (const int64_t n : {2, 3, 4}) {
        for (const int64_t rank : {n, n - 1}) {
            // 1. the points and directions of a full-dimensional and a flat ellipsoid
            const Ellipsoid E = test::random_ellipsoid(rng, n, rank == n ? -1 : rank);
            const auto [Y, L] = E.boundary(40);
            // 2. the norm of each point, and the support of each direction

            bool on_boundary = true, supports = true;
            const std::vector<double> norms = test::norms_of(E, Y);
            for (int64_t i = 0; i < 40; ++i) {
                on_boundary = on_boundary && std::abs(norms[std::size_t(i)] - 1.0) < 1e-6;
                const Tensor l = L.slice(0, i, i + 1).reshape({n});
                supports =
                    supports && std::abs(Y.slice(0, i, i + 1).matmul(l.reshape({n, 1})).item() -
                                         E.support_function(l).item()) < 1e-6;
            }
            check(on_boundary, b + ": the points have the ellipsoid norm 1");
            check(supports, b + ": every point supports its direction");
        }
    }
}

/// A count below 1, an empty ellipsoid and a batch are refused; the answer is the same with the
/// checks off.
void checks_and_their_switch() {
    const Ellipsoid E(Tensor::eye(2));
    check(test::raises([&] { E.boundary(0); }, Error::wrong_value), "boundary: N");
    check(test::raises([&] { Ellipsoid::empty(2).boundary(3); }, Error::empty_set),
          "boundary: empty");
    check(test::raises([&] { Ellipsoid(Tensor::zeros({2, 2, 2})).boundary(3); },
                       Error::not_supported),
          "boundary: a batch");
    const Tensor on = E.boundary(5).first;
    ChecksScope off(false);
    check(close(E.boundary(5).first, on, 0), "boundary: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        boundary_hand_cases(b);
        boundary_property(b);
    });
    checks_and_their_switch();
    return test::finish("ellipsoid boundary");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
