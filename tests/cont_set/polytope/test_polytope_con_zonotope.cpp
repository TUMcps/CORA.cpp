// test_polytope_con_zonotope - Polytope::con_zonotope: the polytope as a constrained zonotope
//
// Property: the constrained zonotope holds the points of the polytope and no others; it is the
//           same set whichever method and interval are used

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@polytope/conZonotope.m
// PROPERTY: contSet/@polytope/conZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "polytope_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the constrained zonotope and the polytope hold the same points of a probe set.
bool same_set(const ConZonotope &cz, const Polytope &P, Rng &rng) {
    for (int k = 0; k < 40; ++k) {
        std::vector<double> x(static_cast<std::size_t>(P.dim()));
        rng.uniform(x.data(), x.size(), -1.5, 2.5);
        const Tensor p = vec(x);
        if (cz.contains(p) != P.contains(p, "exact", 1e-9)) {
            return false;
        }
    }
    return true;
}

/// Both methods, and a given interval, on a triangle given by halfspaces and one by vertices.
void methods(const std::string &b) {
    Rng rng(3);
    const Polytope tri(Tensor({{-1.0, 0.0}, {0.0, -1.0}, {1.0, 1.0}}), vec({0.0, 0.0, 2.0}));
    for (const char *method : {"exact:supportFunc", "exact:vertices"}) {
        check(same_set(tri.con_zonotope(method), tri, rng), b + ": " + method + ": the triangle");
    }
    const Interval wide(vec({-1.0, -1.0}), vec({3.0, 3.0}));
    check(same_set(tri.con_zonotope("exact:supportFunc", wide), tri, rng),
          b + ": a wider interval");
    const Polytope sq(Tensor({{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}}));
    for (const char *method : {"exact:supportFunc", "exact:vertices"}) {
        check(same_set(sq.con_zonotope(method), sq, rng), b + ": " + method + ": vertices");
    }
    const Polytope eq(Tensor({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}),
                      vec({2.0, 2.0, 2.0, 2.0}), Tensor({{1.0, 1.0}}), vec({1.0}));
    check(same_set(eq.con_zonotope(), eq, rng), b + ": with an equality");
    check(same_set(eq.con_zonotope("exact:vertices"), eq, rng), b + ": vertices: with an equality");
    const ConZonotope cz = tri.con_zonotope();
    check(close(cz.c().expand_dims(-1), {1, 1}, 1e-9) &&
              cz.generators().matrix_transpose().shape() == Shape{2, 5},
          b + ": center, generators");
}

/// The special sets: empty, R^n, unbounded, a point.
void special(const std::string &b) {
    check(!Polytope::empty(2).con_zonotope().contains(vec({0.0, 0.0})), b + ": the empty set");
    check(close(Polytope(Tensor({{1.0, 2.0}})).con_zonotope().c().expand_dims(-1), {1, 2}, 1e-9),
          b + ": a point");
}

/// What is refused.
void refusals() {
    const Polytope sq(Tensor({{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}}));
    check(test::raises([&] { sq.con_zonotope("nope"); }, Error::wrong_value),
          "con_zonotope: method");
    check(test::raises([&] { sq.con_zonotope("exact:supportFunc", Interval::unbounded(3)); },
                       Error::dimension_mismatch),
          "con_zonotope: the interval has the dimension of the set");
    check(test::raises([&] { Polytope::inf(2).con_zonotope(); }, Error::special_error),
          "con_zonotope: R^n is unbounded");
    const Polytope open(Tensor({{1.0, 0.0}}), vec({1.0}));
    check(test::raises([&] { open.con_zonotope(); }, Error::special_error),
          "con_zonotope: a halfspace is unbounded");
    check(test::raises([&] { open.con_zonotope("exact:vertices"); }, Error::special_error),
          "con_zonotope: vertices of an unbounded set");
    ChecksScope off(false);
    check(close(sq.con_zonotope().c().expand_dims(-1), {0.5, 0.5}, 1e-9),
          "con_zonotope: the same with the checks off");
}

/// The constrained zonotope holds the probes the polytope holds, and has its interval.
void properties(const std::string &b) {
    Rng rng(4);
    for (const int n : {2, 3}) {
        const Polytope Q = test::random_polytope(rng, n, n + 2);
        for (const char *method : {"exact:supportFunc", "exact:vertices"}) {
            const ConZonotope cz = Q.con_zonotope(method);
            // the same interval, the same probes
            const Interval box = Q.interval(), hull = cz.interval();
            check(close(hull.inf(), box.inf(), 1e-6) && close(hull.sup(), box.sup(), 1e-6),
                  b + ": " + method + ": the same interval, " + std::to_string(n) + "D");
            bool same = true;
            for (int k = 0; k < 30; ++k) {
                std::vector<double> x(static_cast<std::size_t>(n));
                rng.uniform(x.data(), x.size(), -3.5, 3.5);
                const Tensor p = vec(x);
                same = same && cz.contains(p, "exact", 1e-9) == Q.contains(p, "exact", 1e-9);
            }
            check(same, b + ": " + method + ": the same probes, " + std::to_string(n) + "D");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        properties(b);
        methods(b);
        special(b);
    });
    refusals();
    return test::finish("polytope con_zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
