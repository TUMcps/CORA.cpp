// test_capsule_representsa - Capsule representsa: the types CORA answers without a conversion

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "testing.h"

#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed for a point, a segment, a ball, a proper capsule, a line in 1D and the empty one.
void representsa_known(const std::string &b) {
    const Capsule point(vec({0.0, 0.0})), shifted(vec({1.0, 0.0})),
        segment(vec({0.0, 0.0}), vec({1.0, 0.0}), 0.0);
    const Capsule ball(vec({0.0, 0.0}), vec({0.0, 0.0}), 1.0),
        full(vec({0.0, 0.0}), vec({1.0, 0.0}), 1.0);
    // points and segments first
    check(point.representsa("origin") && point.representsa("point"), b + ": the origin is a point");
    check(!shifted.representsa("origin") && shifted.representsa("point"), b + ": a shifted point");
    check(!segment.representsa("point") && segment.representsa("zonotope") &&
              segment.representsa("polytope"),
          b + ": a segment");
    check(segment.representsa("interval") &&
              !Capsule(vec({0.0, 0.0}), vec({1.0, 1.0}), 0.0).representsa("interval"),
          b + ": interval needs an axis");
    // balls, capsules and the empty set
    check(ball.representsa("ellipsoid") && !full.representsa("ellipsoid") &&
              !ball.representsa("zonotope"),
          b + ": a ball");
    check(full.representsa("capsule") && full.representsa("convexSet") &&
              !full.representsa("halfspace"),
          b + ": a capsule");
    check(!full.representsa("emptySet") && Capsule::empty(2).representsa("emptySet"),
          b + ": emptySet");
    check(Capsule(vec({1.0}), vec({2.0}), 1.0).representsa("zonotope") &&
              full.representsa("hyperplane") == false,
          b + ": 1D");
    // in 1D only a point (CORALean Capsule.representsa_hyperplane_cora_counterexample)
    check(Capsule(vec({1.0})).representsa("hyperplane") &&
              !Capsule(vec({0.0}), vec({1.0}), 0.5).representsa("hyperplane") &&
              !Capsule(vec({0.0}), vec({1.0}), 0.0).representsa("hyperplane"),
          b + ": hyperplane in 1D");
    check(Capsule::empty(2).representsa("capsule") && !Capsule::empty(2).representsa("point"),
          b + ": the empty capsule");
    check(point.representsa("origin", 0.0) &&
              Capsule(vec({1e-9, 0.0})).representsa("origin", 1e-6) &&
              !Capsule(vec({1e-3, 0.0})).representsa("origin", 1e-6),
          b + ": the tolerance");
}

/// An unknown type, a type CORA refuses, a batch, a negative tolerance; checks off works.
void checks_and_their_switch() {
    const Capsule C(vec({1.0, 2.0}), vec({3.0, 4.0}), 0.5);
    check(test::raises([&] { C.representsa("sphere"); }, Error::wrong_value),
          "representsa: unknown type");
    check(test::raises([&] { C.representsa("levelSet"); }, Error::not_supported),
          "representsa: levelSet");
    check(test::raises([&] { C.representsa("point", -1.0); }, Error::wrong_value),
          "representsa: tol");
    const Tensor z = Tensor::zeros({2, 2});
    check(test::raises([&] { Capsule(z, z, 0.0).representsa("point"); }, Error::not_supported),
          "representsa: batch");
    ChecksScope off(false);
    check(!C.representsa("point"), "representsa: works with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { representsa_known(b); });
    checks_and_their_switch();
    return test::finish("capsule representsa");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
