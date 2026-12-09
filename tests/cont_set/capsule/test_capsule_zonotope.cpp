// test_capsule_zonotope - Capsule zonotope: the segment plus the interval enclosure of the ball

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/zonotope.m
// PROPERTY: contSet/@capsule/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "capsule_testing.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed: the generators are g and r I; no radius adds none.
void zonotope_known(const std::string &b) {
    const Capsule C(vec({1.0, 2.0}), vec({3.0, 4.0}), 0.5);
    const Zonotope Z = C.zonotope();
    check(close(Z.center().expand_dims(-1), {1, 2}, 0) &&
              Z.generators().matrix_transpose().shape() == Shape({2, 3}),
          b + ": c and 1 + n generators");
    check(close(Z.generators().matrix_transpose(), {3, 0.5, 0, 4, 0, 0.5}, 0), b + ": g, r I");
    check(C.plus(vec({0.0, 0.0})).zonotope().dim() == 2, b + ": after plus");
    check((Capsule(vec({1.0, 2.0}), vec({3.0, 4.0}), 0.0).zonotope())
                  .generators()
                  .matrix_transpose()
                  .shape() == Shape({2, 1}),
          b + ": r = 0 adds nothing");
}

/// Stated property: every sampled point of the capsule lies in the zonotope.
void zonotope_property(const std::string &b) {
    Rng rng(67);
    for (int k = 0; k < 3; ++k) {
        const Capsule C = test::random_capsule(rng, 3);
        check(C.zonotope().contains(test::sample_points(C, rng, 12), "exact", 1e-9).all(),
              b + ": the points are inside");
    }
}

/// The empty capsule is refused; with the checks off a valid call is the same.
void checks_and_their_switch() {
    check(test::raises([] { Capsule::empty(2).zonotope(); }, Error::empty_set), "zonotope: empty");
    const Capsule C(vec({1.0, 2.0}), vec({3.0, 4.0}), 0.5);
    ChecksScope off(false);
    check(C.zonotope().generators().matrix_transpose().shape() == Shape({2, 3}),
          "zonotope: works with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        zonotope_known(b);
        zonotope_property(b);
    });
    checks_and_their_switch();
    return test::finish("capsule zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
