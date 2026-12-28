// test_ellipsoid_enclose_points - Ellipsoid::enclose_points: an ellipsoid around a point cloud

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Victor Gassmann
// CORA: contSet/@ellipsoid/enclosePoints.m
// PROPERTY: contSet/@ellipsoid/enclosePoints.m
// CORA.cpp: coracpp/ellipsoid/flat_enclosure
// PROPERTY: coracpp/ellipsoid/flat_enclosure

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "ellipsoid_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed: a line of points is its range, a single point is a point, a symmetric cloud
/// is centered at its mean.
void enclose_points_known(const std::string &b) {
    // two points on the x axis: the segment [1, 3], radius 1 around 2
    const Ellipsoid segment = Ellipsoid::enclose_points(Tensor({{1.0, 0.0}, {3.0, 0.0}}));
    check(close(segment.q(), {2, 0}, 1e-12), b + ": the center of a segment");
    check(close(segment.Q().abs(), {1, 0, 0, 0}, 1e-12) && !segment.is_full_dim(),
          b + ": a degenerate cloud: the range, Q = diag(1, 0)");
    // one point: that point (CORA raises an error)
    const Ellipsoid point = Ellipsoid::enclose_points(Tensor({{2.0, 3.0}, {2.0, 3.0}}));
    check(close(point.q(), {2, 3}, 0) && close(point.Q(), Tensor::zeros({2, 2}), 0),
          b + ": coinciding points give the point");
    check(close(Ellipsoid::enclose_points(Tensor({{4.0, 5.0}})).q(), {4, 5}, 0), b + ": one row");
    // the corners of a square: center 0, every corner inside, the farthest on the boundary
    const Tensor corners({{1.0, 1.0}, {1.0, -1.0}, {-1.0, 1.0}, {-1.0, -1.0}});
    const Ellipsoid square = Ellipsoid::enclose_points(corners);
    check(close(square.q(), {0, 0}, 1e-12) && test::all_inside(square, corners),
          b + ": the corners of a square");
    check(test::close(Tensor({{test::norms_of(square, corners)[0]}}), Tensor({{1.0}}), 1e-9),
          b + ": the farthest point is on the boundary");
    // one dimension: the range
    const Ellipsoid line = Ellipsoid::enclose_points(Tensor({{1.0}, {2.0}, {7.0}}));
    check(close(line.q(), {4}, 1e-12) && close(line.Q(), {9}, 1e-12), b + ": one dimension");
}

/// Stated property: every point is in the ellipsoid, also for fewer points than dimensions and for
/// clouds in a subspace.
void enclose_points_property(const std::string &b) {
    cora::Rng rng(13);
    for (const int64_t count : {2, 3, 5, 40}) {
        const Tensor P = test::normal_matrix(rng, 4, count).matrix_transpose();
        check(test::all_inside(Ellipsoid::enclose_points(P), P), b + ": a random cloud");
    }
    // a cloud in a plane of R^4
    const Tensor plane =
        test::normal_matrix(rng, 4, 2).matmul(test::normal_matrix(rng, 2, 30)).matrix_transpose();
    const Ellipsoid E = Ellipsoid::enclose_points(plane);
    check(test::all_inside(E, plane) && !E.is_full_dim(), b + ": a cloud in a plane");
    check(close(E.q(), plane.mean(0, false), 1e-12), b + ": the center is the mean");
}

/// The least ellipsoid: the circle through the corners of a square, the Steiner ellipse of a
/// triangle (4/3 of the covariance form), inner points change nothing; flat and shifted clouds.
void min_volume_known(const std::string &b) {
    const Tensor square({{3.0, 1.0}, {1.0, 1.0}, {1.0, -1.0}, {3.0, -1.0}, {2.0, 0.5}});
    const Ellipsoid E = Ellipsoid::enclose_points(square, "min-vol");
    check(close(E.q(), {2, 0}, 1e-6) && close(E.Q(), {2, 0, 0, 2}, 1e-6), b + ": min-vol, square");
    const Tensor triangle({{0.0, 0.0}, {3.0, 0.0}, {0.0, 3.0}});
    const Ellipsoid T = Ellipsoid::enclose_points(triangle, "min-vol");
    check(close(T.q(), {1, 1}, 1e-6) && close(T.Q(), {4, -2, -2, 4}, 1e-5),
          b + ": min-vol, triangle: 2/3 of the sum of (p - q)(p - q)'");
    const Tensor lifted = square.matmul(Tensor({{1.0, 0.0, 1.0}, {0.0, 1.0, 1.0}}));
    const Ellipsoid F = Ellipsoid::enclose_points(lifted, "min-vol");
    check(test::all_inside(F, lifted, 1e-8) && !F.is_full_dim() && close(F.q(), {2, 0, 2}, 1e-6),
          b + ": min-vol, a cloud in a plane");
}

/// An empty cloud and a wrong method are refused; with the checks off the result is the same.
void checks_and_their_switch() {
    check(
        test::raises([] { Ellipsoid::enclose_points(Tensor::zeros({0, 2})); }, Error::wrong_value),
        "enclose_points: at least one point");
    check(test::raises([] { Ellipsoid::enclose_points(Tensor({{1.0}, {2.0}}), "mean"); },
                       Error::wrong_value),
          "enclose_points: the method is cov or min-vol");
    const Tensor P({{1.0, 0.0}, {2.0, 1.0}, {0.0, 3.0}});
    check(Ellipsoid::enclose_points(Tensor({{1.0}, {3.0}}), "min-vol").Q().item() == 1.0,
          "enclose_points: min-vol of one dimension needs no solver, as in CORA");
    const Ellipsoid on = Ellipsoid::enclose_points(P);
    ChecksScope off(false);
    check(close(Ellipsoid::enclose_points(P).Q(), on.Q(), 0),
          "enclose_points: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        enclose_points_known(b);
        enclose_points_property(b);
        min_volume_known(b);
    });
    checks_and_their_switch();
    return test::finish("ellipsoid enclose_points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
