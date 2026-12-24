// test_capsule_polytope - Capsule polytope: exact for a segment, outer for the rest

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@capsule/polytope.m
// PROPERTY: contSet/@capsule/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "capsule_testing.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed: one dimension, a point, a segment and the empty capsule.
void polytope_known(const std::string &b) {
    const Capsule line(vec({1.0}), vec({2.0}), 0.5);
    const Polytope P1 = line.polytope();
    check(P1.contains(vec({-1.4})) && P1.contains(vec({3.4})) && !P1.contains(vec({3.6})) &&
              !P1.contains(vec({-1.6})),
          b + ": 1D is [-1.5, 3.5]");
    check(Capsule(vec({1.0, 2.0})).polytope().contains(vec({1.0, 2.0})), b + ": a point");
    const Capsule segment(vec({1.0, 1.0}), vec({1.0, 1.0}), 0.0);
    const Polytope S = segment.polytope();
    // the rows of the segment are rounded: a point on it is held within a tolerance
    const double tol = default_tol(DType::float64);
    check(S.contains(vec({1.0, 1.0}), "exact", tol) && S.contains(vec({1.9, 1.9}), "exact", tol) &&
              !S.contains(vec({1.0, 1.5}), "exact", tol) &&
              !S.contains(vec({2.2, 2.2}), "exact", tol),
          b + ": a segment");
    check(!Capsule::empty(2).polytope().contains(vec({0.0, 0.0})), b + ": empty");
}

/// Stated property: the outer polytope of a capsule holds its points, by method "outer", also for a
/// ball.
void polytope_property(const std::string &b) {
    Rng rng(71);
    for (int k = 0; k < 4; ++k) {
        const Capsule C = k == 3 ? Capsule(vec({0.5, 1.0, 2.0}), vec({0.0, 0.0, 0.0}), 0.7)
                                 : test::random_capsule(rng, 3);
        check(C.polytope("outer").contains(test::sample_points(C, rng, 20), "exact", 1e-9).all(),
              b + ": the points are inside");
    }
}

/// Exact has no polytope for a proper capsule, inner is not supported, a bad method, a batch.
void checks_and_their_switch() {
    const Capsule C(vec({1.0, 2.0}), vec({3.0, 4.0}), 0.5);
    check(test::raises([&] { C.polytope(); }, Error::no_exact_alg), "polytope: exact");
    check(test::raises([&] { C.polytope("inner"); }, Error::not_supported), "polytope: inner");
    check(test::raises([&] { C.polytope("middle"); }, Error::wrong_value), "polytope: method");
    ChecksScope off(false);
    check(C.polytope("outer").dim() == 2, "polytope: works with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        polytope_known(b);
        polytope_property(b);
    });
    checks_and_their_switch();
    return test::finish("capsule polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
