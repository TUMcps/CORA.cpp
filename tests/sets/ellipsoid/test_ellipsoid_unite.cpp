// test_ellipsoid_unite - Ellipsoid unite: the empty, point and refused cases

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       06-November-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "sets/ellipsoid/private/priv_exact_shape.h"
#include "testing.h"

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

/// Hand-computed: empty operands, a point inside either way, inner; two equal balls, a ball and a
/// point, flat ellipsoids on one line, a polytope, a list.
void unite_known(const std::string &b) {
    const Ellipsoid E(vec({1.0, 2.0}), Tensor({{4.0, 0.0}, {0.0, 1.0}}));
    const Ellipsoid inside(vec({1.0, 2.0}), Tensor::zeros({2, 2}));
    check(E.unite(inside).isequal(E) && inside.unite(E).isequal(E),
          b + ": a point inside, either way");
    check(E.unite(Ellipsoid::empty(2)).isequal(E) && Ellipsoid::empty(2).unite(E).isequal(E),
          b + ": empty");
    const Ellipsoid far(vec({9.0, 9.0}), Tensor::eye(2) * 0.01);
    check(E.unite(far, "inner").isequal(E), b + ": inner is the ellipsoid itself");
    check(E.unite(vec({1.0, 2.0})).isequal(E), b + ": a point inside");
    check(unite(E, inside).is<Ellipsoid>(), b + ": registry");
    // circles at (+-1, 0): x^2/A + y^2/B = 1 touches them if A = B^2/(B - 1), least area at B = 3/2
    const Tensor unit = Tensor::eye(2);
    const Ellipsoid right(vec({1.0, 0.0}), unit), left(vec({-1.0, 0.0}), unit);
    const Ellipsoid both = right.unite(left);
    check(close(both.q(), {0, 0}, 1e-6) && close(both.Q(), {4.5, 0, 0, 1.5}, 1e-5),
          b + ": two circles");
    check(both.contains(right, "exact", 1e-9) && both.contains(left, "exact", 1e-9),
          b + ": it holds both");
    // on a line: the interval [-1, 3]
    const Ellipsoid flat(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 0.0}}));
    const Ellipsoid line = flat.unite(vec({3.0, 0.0}));
    check(close(line.q(), {1, 0}, 1e-6) && close(line.Q(), {4, 0, 0, 0}, 1e-6),
          b + ": a flat ellipsoid and a point on its line");
    // the four corners of the square together: the circle through them
    const std::vector<Ellipsoid> corners = {{vec({1.0, 1.0}), unit * 0.0},
                                            {vec({1.0, -1.0}), unit * 0.0},
                                            {vec({-1.0, 1.0}), unit * 0.0}};
    check(close(Ellipsoid(vec({-1.0, -1.0}), unit * 0.0).unite(corners).Q(), {2, 0, 0, 2}, 1e-6),
          b + ": a list of points");
    const Polytope P(Tensor({{2.0, 0.0}, {3.0, 0.0}, {2.0, 1.0}}));
    check(E.unite(P).contains(P.V(), "exact", 1e-8).all() && E.unite(P, "inner").isequal(E),
          b + ": a polytope");
}

/// A dimension mismatch and a bad mode are refused; with the checks off a valid call is the same.
void checks_and_their_switch() {
    const Ellipsoid E(vec({1.0, 2.0}), Tensor({{4.0, 0.0}, {0.0, 1.0}}));
    check(test::raises([&] { E.unite(Ellipsoid(Tensor::eye(3))); }, Error::dimension_mismatch),
          "unite: dimension");
    check(test::raises([&] { E.unite(Polytope(Tensor({{1.0}}))); }, Error::dimension_mismatch),
          "unite: the dimension of a polytope");
    check(test::raises([&] { E.unite(E, "middle"); }, Error::wrong_value), "unite: mode");
    check(test::raises([&] { E.unite(vec({1.0})); }, Error::dimension_mismatch), "unite: point");
    ChecksScope off(false);
    check(E.unite(E, "inner").isequal(E), "unite: works with the checks off");
}

/// The union holds both, proved exactly at a share of 1e-9: of the ellipsoids, some touch it at two
/// opposite points, where it once missed them by a share of 1e-4.
void holds_both() {
    for (const std::uint64_t seed : {2, 16, 415, 823, 1135, 1, 3}) {
        Rng rng(seed);
        const int64_t n = 1 + int64_t(seed) % 3;
        const auto random = [&] {
            const Tensor A = Tensor::from_data(rng.normal(std::size_t(n * n), 1.0), {n, n});
            const Tensor q = Tensor::from_data(rng.normal(std::size_t(n), 1.0), {n});
            return Ellipsoid(q, A.matmul(A.matrix_transpose()) + Tensor::eye(n) * 0.01);
        };
        const Ellipsoid E1 = random(), E2 = random(), E = E1.unite(E2);
        const Ellipsoid grown(E.q(), E.Q() * (1.0 + 1e-9));
        for (const Ellipsoid &S : {E1, E2}) {
            check(priv_exact_contains(grown, priv_exact_body(S), 0.0),
                  "seed " + std::to_string(seed) + ": the union holds both");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { unite_known(b); });
    checks_and_their_switch();
    holds_both();
    return test::finish("ellipsoid unite");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
