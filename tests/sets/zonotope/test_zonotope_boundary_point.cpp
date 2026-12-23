// test_zonotope_boundary_point - zonotope boundary_point: where a ray leaves the zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonotope/boundaryPoint.m
// PROPERTY: contSet/@zonotope/boundaryPoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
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

Zonotope diamond() { return Zonotope(vec({0.0, 0.0}), Tensor({{1.0, 1.0}, {1.0, -1.0}})); }

/// Hand-computed rays: from the center, from another start, and in one dimension.
void known_rays(const std::string &b) {
    const Zonotope Z = diamond();
    check(close(Z.boundary_point(vec({1.0, 0.0})), std::vector<double>{2, 0}, 1e-9),
          b + ": from the center along x");
    check(close(Z.boundary_point(vec({3.0, 3.0})), std::vector<double>{1, 1}, 1e-9),
          b + ": the direction need not be a unit vector");
    check(close(Z.boundary_point(vec({1.0, 1.0}), vec({1.0, 0.0})), std::vector<double>{1.5, 0.5},
                1e-9),
          b + ": from (1, 0) along (1, 1)");
    const Zonotope Z1(vec({3.0}), Tensor({{1.0}, {-2.0}}));
    check(close(Z1.boundary_point(vec({-1.0})), std::vector<double>{0}, 0), b + ": 1-D, left");
    check(close(Z1.boundary_point(vec({2.0})), std::vector<double>{6}, 0), b + ": 1-D, right");
}

/// Stated property: the point is in the zonotope, a little further out it is not, and it is on the
/// ray from the start.
void the_point_is_on_the_boundary(const std::string &b) {
    cora::Rng rng(27);
    for (int trial = 0; trial < 8; ++trial) {
        const Zonotope Z = Zonotope::generate_random(rng, 3, std::nullopt, 5);
        const std::vector<double> dir = test::random_direction(rng, 3);
        const Tensor d = vec(dir);
        const Tensor &c = Z.center();                                         // a point (n)
        const Tensor start = c + (Z.rand_point(1, rng).squeeze(0) - c) * 0.5; // an interior point
        for (const Tensor &s : {c, start}) {
            const Tensor x = Z.boundary_point(d, s);
            check(Z.contains(x, "exact", 1e-6), b + ": the boundary point is in the set");
            check(!Z.contains(s + (x - s) * 1.001, "exact", default_tol(DType::float64)),
                  b + ": a little further out it is not");
            const Tensor along = x - s;
            const std::vector<double> a = along.data();
            const double t = a[0] / dir[0];
            check(t > 0 && close(a[1], t * dir[1], 1e-8) && close(a[2], t * dir[2], 1e-8),
                  b + ": on the ray from the start");
        }
    }
}

/// A large program (#514): a seeded 50 x 100 zonotope with standard normal generators; the point
/// along each direction, from the center and from an interior start, is on the boundary (zonotope
/// norm 1 from the center, and a little further out is not contained).
void a_large_zonotope(const std::string &b) {
    cora::Rng rng(514);
    const int64_t n = 50, m = 100;
    std::vector<double> g(std::size_t(n * m));
    rng.normal(g.data(), g.size(), 1.0);
    const Zonotope Z(vec(std::vector<double>(std::size_t(n), 0.0)), Tensor::from_data(g, {m, n}));
    for (int trial = 0; trial < 4; ++trial) {
        const Tensor d = vec(test::random_direction(rng, int(n)));
        const Tensor x = Z.boundary_point(d);
        check(close(Z.zonotope_norm(x), std::vector<double>{1.0}, 1e-6),
              b + ": 50 x 100, from the center: norm 1");
        check(Z.contains(x, "exact", 1e-6) &&
                  !Z.contains(x * 1.001, "exact", default_tol(DType::float64)),
              b + ": 50 x 100, from the center: on the boundary");
        const Tensor start = Z.rand_point(1, rng).squeeze(0) * 0.5;
        const Tensor y = Z.boundary_point(d, start);
        check(Z.contains(y, "exact", 1e-6) &&
                  !Z.contains(start + (y - start) * 1.001, "exact", default_tol(DType::float64)),
              b + ": 50 x 100, from an interior start: on the boundary");
    }
}

/// A zero direction, a start outside, and wrong shapes are refused; with the checks off the
/// result is the same.
void checks_and_their_switch() {
    const Zonotope Z = diamond();
    check(test::raises([&] { Z.boundary_point(vec({0.0, 0.0})); }, Error::wrong_value),
          "boundary_point: the zero direction");
    check(test::raises([&] { Z.boundary_point(vec({1.0, 0.0}), vec({5.0, 0.0})); },
                       Error::wrong_value),
          "boundary_point: a start outside");
    check(test::raises([&] { Z.boundary_point(vec({1.0, 0.0, 0.0})); }, Error::dimension_mismatch),
          "boundary_point: a direction of dimension 3");
    check(test::raises([&] { Z.boundary_point(vec({1.0, 0.0}), vec({0.0})); },
                       Error::dimension_mismatch),
          "boundary_point: a start of dimension 1");
    check(test::raises([&] { Zonotope::stack({Z, Z}).boundary_point(vec({1.0, 0.0})); },
                       Error::not_supported),
          "boundary_point: a batch");
    const Tensor on = Z.boundary_point(vec({1.0, 0.0}));
    ChecksScope off(false);
    check(close(Z.boundary_point(vec({1.0, 0.0})), on, 0), "boundary_point: checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        known_rays(b);
        the_point_is_on_the_boundary(b);
        a_large_zonotope(b);
    });
    checks_and_their_switch();
    return test::finish("zonotope boundary_point");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
