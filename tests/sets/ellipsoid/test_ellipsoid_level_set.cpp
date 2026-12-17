// test_ellipsoid_level_set - Ellipsoid::level_set and LevelSet(Ellipsoid)
//
// A hand case (a ball around (1, 0)); the stated property on random ellipsoids: the level set holds
// the same points as the ellipsoid, on points around it, the constructor forwards; a flat or empty
// ellipsoid has no level set, and the answer is the same with the checks off.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/levelSet.m
// PROPERTY: contSet/@ellipsoid/levelSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/level_set/level_set.h"
#include "ellipsoid_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The level set of a ball holds its inside and not the outside.
void level_set_hand_case(const std::string &b) {
    const Ellipsoid ball(vec({1.0, 0.0}), Tensor::eye(2));
    const LevelSet level_set = ball.level_set();
    check(level_set.contains(vec({1.5, 0.0})).all() && !level_set.contains(vec({2.5, 0.0})).all(),
          b + ": the level set of a ball");
}

/// The level set agrees with the ellipsoid on points around it.
void level_set_property(const std::string &b) {
    Rng rng(4);
    for (const int64_t n : {2, 3}) {
        const Ellipsoid E = test::random_ellipsoid(rng, n);
        // 1. points up to 1.4 times the radius, inside and outside
        const Tensor P = test::ellipsoid_points(E, rng, 300) * 1.4 - E.q() * 0.4;
        // 2. the same flags
        check(E.contains(P, "exact", 1e-9).tensor().data() ==
                  E.level_set().contains(P, 1e-9).tensor().data(),
              b + ": the level set holds the same points");
        check(LevelSet(E).dim() == n, b + ": the constructor forwards");
    }
}

/// A flat ellipsoid has no level set, an empty one neither; the answer is the same with the checks
/// off.
void checks_and_their_switch() {
    check(test::raises([&] { Ellipsoid(Tensor({{1.0, 0.0}, {0.0, 0.0}})).level_set(); },
                       Error::degenerate_set),
          "level_set: flat");
    check(test::raises([&] { Ellipsoid::empty(2).level_set(); }, Error::empty_set),
          "level_set: empty");
    const Ellipsoid E(Tensor::eye(2));
    const bool inside = E.level_set().contains(vec({0.5, 0.0})).all();
    ChecksScope off(false);
    check(E.level_set().contains(vec({0.5, 0.0})).all() == inside,
          "level_set: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        level_set_hand_case(b);
        level_set_property(b);
    });
    checks_and_their_switch();
    return test::finish("ellipsoid level_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
