// test_ellipsoid_vertices - Ellipsoid vertices: a circumscribed polygon, an enclosing zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/vertices_.m
// CORA: contSet/@ellipsoid/plot3D.m
// PROPERTY: contSet/@ellipsoid/vertices_.m
// PROPERTY: contSet/@ellipsoid/plot3D.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "ellipsoid_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Stated property: every vertex is at 1 / cos(pi / 256) in the norm of the ellipsoid (the polygon
/// is circumscribed), the outline is counter-clockwise, and its hull contains the ellipsoid.
void vertices_in_the_plane(const std::string &b) {
    Rng rng(139);
    const double out = 1 / std::cos(std::acos(-1.0) / 256);
    for (int k = 0; k < 3; ++k) {
        const Ellipsoid E = test::random_ellipsoid(rng, 2);
        const Tensor V = E.vertices();
        check(V.shape() == Shape{256, 2}, b + ": 256 vertices");
        bool outside = true;
        for (const double x : test::norms_of(E, V)) {
            outside = outside && std::abs(x - out) < 1e-6;
        }
        check(outside, b + ": just outside the boundary");
        // the shoelace sum is twice the area, positive for a counter-clockwise outline
        const std::vector<std::vector<double>> p = test::vertex_rows(V);
        double area = 0;
        for (std::size_t i = 0; i < p.size(); ++i) {
            area += p[i][0] * p[(i + 1) % p.size()][1] - p[(i + 1) % p.size()][0] * p[i][1];
        }
        check(area > 0 && std::abs(area / 2 - E.volume().item()) < 0.01 * E.volume().item(),
              b + ": counter-clockwise, area near pi sqrt(det Q)");
        check(test::vertices_enclose(E, V, rng), b + ": the hull contains the ellipsoid");
    }
}

/// In one dimension the two ends; in space and in four dimensions an enclosing zonotope's vertices.
void vertices_beyond_the_plane(const std::string &b) {
    check(test::close(Ellipsoid(test::vec({1}), Tensor({{4.0}})).vertices(), {-1, 3}) ||
              test::close(Ellipsoid(test::vec({1}), Tensor({{4.0}})).vertices(), {3, -1}),
          b + ": 1 -+ 2 in one dimension");
    Rng rng(149);
    for (const int n : {3, 4}) {
        const Ellipsoid E = test::random_ellipsoid(rng, n);
        check(test::vertices_enclose(E, E.vertices(), rng),
              b + ": the hull contains the ellipsoid in " + std::to_string(n) + "D");
    }
    check(Ellipsoid(Tensor::eye(3)).vertices().size(-2) == 20 * 19 + 2,
          b + ": a zonotope of 20 generators in space");
}

/// The empty ellipsoid is refused; with the checks off a valid call works.
void checks_and_their_switch() {
    check(test::raises([] { Ellipsoid::empty(2).vertices(); }, Error::empty_set),
          "vertices: empty");
    ChecksScope off(false);
    check(Ellipsoid(Tensor::eye(2)).vertices().size(-2) == 256,
          "vertices: works with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        vertices_in_the_plane(b);
        vertices_beyond_the_plane(b);
    });
    checks_and_their_switch();
    return test::finish("ellipsoid vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
