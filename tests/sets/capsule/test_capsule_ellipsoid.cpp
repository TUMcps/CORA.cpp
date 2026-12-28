// test_capsule_ellipsoid - Capsule ellipsoid: a ball is the ellipsoid r^2 I

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Matthias Althoff
// CORA: contSet/@capsule/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "capsule_testing.h" // IWYU pragma: keep
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed: the ball, the empty capsule; a generator has no exact ellipsoid.
void ellipsoid_known(const std::string &b) {
    const Capsule ball(vec({1.0, 2.0}), vec({0.0, 0.0}), 3.0);
    const Ellipsoid E = ball.ellipsoid();
    check(close(E.Q(), {9, 0, 0, 9}, 0) && close(E.q(), {1, 2}, 0), b + ": r^2 I at c");
    check(close(ball.ellipsoid("outer").Q(), E.Q(), 0), b + ": a ball ignores the method");
    check(Capsule::empty(3).ellipsoid().dim() == 3 && Capsule::empty(3).ellipsoid().is_empty(),
          b + ": empty");
}

/// With a generator: the outer ellipsoid holds the capsule and the inner one lies in it, with the
/// semi-axes |g| + r and r; in one dimension both are the capsule.
void with_generator(const std::string &b) {
    Rng rng(7);
    const Capsule C(vec({1.0, 2.0, 0.0}), vec({0.0, 3.0, 4.0}), 0.5);
    const Ellipsoid outer = C.ellipsoid("outer"), inner = C.ellipsoid("inner");
    check(outer.contains(C.rand_point(200, "extreme", rng), "exact", 1e-9).all() &&
              close(outer.q(), C.c(), 1e-5),
          b + ": outer");
    check(C.contains(inner.rand_point(200, "extreme", rng), "exact", 1e-9).all(), b + ": inner");
    check(close(inner.Q().eigh().first, {0.25, 0.25, 30.25}, 1e-12), b + ": the semi-axes");
    const Capsule segment(vec({1.0}), vec({2.0}), 1.0);
    check(close(segment.ellipsoid("outer").Q(), {9}, 1e-6) &&
              close(segment.ellipsoid("inner").Q(), {9}, 1e-14),
          b + ": one dimension");
}

/// Refusals: a generator is no exact ellipsoid, a bad method.
void checks_and_their_switch() {
    const Capsule C(vec({1.0, 2.0}), vec({3.0, 4.0}), 0.5);
    check(test::raises([&] { C.ellipsoid(); }, Error::no_exact_alg),
          "ellipsoid: exact with a generator");
    check(test::raises([&] { C.ellipsoid("middle"); }, Error::wrong_value), "ellipsoid: method");
    const Capsule ball(vec({1.0, 2.0}), vec({0.0, 0.0}), 3.0);
    ChecksScope off(false);
    check(ball.ellipsoid().dim() == 2, "ellipsoid: works with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        ellipsoid_known(b);
        with_generator(b);
    });
    checks_and_their_switch();
    return test::finish("capsule ellipsoid");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
