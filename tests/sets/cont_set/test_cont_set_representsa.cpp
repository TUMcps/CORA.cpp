// test_cont_set_representsa - ContSet::representsa through the base class, on several classes
//
// What boxes, the empty set, the whole space and the origin represent, as the classes answer.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/representsa_.m
// PROPERTY: contSet/@contSet/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// representsa: through the base class the answer of the class, noops for a class without.
void representsa_of_every_class(const std::string &b) {
    const Interval box(vec({0.0, 0.0}), vec({1.0, 1.0}));
    const Zonotope Zb(box);
    const Polytope Pb(box);
    // random boxes are intervals and polytopes in every class
    Rng rng(4);
    for (int i = 0; i < 5; ++i) {
        const std::vector<double> lo = rng.uniform(3, -2.0, 2.0), w = rng.uniform(3, 0.1, 2.0);
        const Interval R(vec(lo), vec({lo[0] + w[0], lo[1] + w[1], lo[2] + w[2]}));
        const Zonotope RZ(R);
        const Polytope RP(R);
        for (const ContSet *S : std::vector<const ContSet *>{&R, &RZ, &RP}) {
            check(S->representsa("interval") && S->representsa("polytope") &&
                      !S->representsa("point"),
                  b + ": a random box in " + S->class_name());
        }
    }
    // a capsule and the sets without a point
    const Capsule cap(vec({0.0, 0.0}), vec({1.0, 0.0}), 0.5);
    for (const ContSet *S : std::vector<const ContSet *>{&box, &Zb, &Pb}) {
        check(S->representsa("interval") && S->representsa("polytope"),
              b + ": a box is an interval and a polytope: " + S->class_name());
        check(!S->representsa("emptySet") && !S->representsa("origin"),
              b + ": a box is neither empty nor the origin: " + S->class_name());
    }
    check(box.representsa("zonotope") && Zb.representsa("zonotope"), b + ": a box is a zonotope");
    const ContSet &C = cap;
    check(!C.representsa("emptySet") && !C.representsa("origin"), b + ": a capsule");
    check(EmptySet(3).representsa("emptySet"), b + ": the empty set");
    // a polygon and a bundle answer through the base class
    const Polygon square(Tensor({{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}}));
    const ZonoBundle bundle({Zb, Zb});
    for (const ContSet *S : std::vector<const ContSet *>{&square, &bundle}) {
        check(!S->representsa("emptySet"), b + ": not empty: " + S->class_name());
    }
    check(Fullspace(3).representsa("fullspace"), b + ": the whole space");
    check(Zonotope::origin(2).representsa("origin"), b + ": the origin");
    const Ellipsoid E(Tensor::eye(2));
    const ContSet &SE = E;
    check(test::raises([&] { SE.representsa("origin"); }, Error::noops) ||
              !SE.representsa("emptySet"),
          b + ": a class without it refuses or answers");
    // with the checks off the class answers as before
    ChecksScope off(false);
    const ContSet &B = box;
    check(B.representsa("interval"), b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { representsa_of_every_class(b); });
    return test::finish("cont_set representsa");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
