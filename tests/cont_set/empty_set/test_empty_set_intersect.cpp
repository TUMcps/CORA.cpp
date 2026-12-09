// test_empty_set_intersect - EmptySet intersect: the empty set, whatever the other set is

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/and_.m
// PROPERTY: contSet/@emptySet/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/registry.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void the_intersection_is_empty(const std::string &b) {
    const EmptySet E(2);
    const Interval I(test::vec({0.0, 0.0}), test::vec({1.0, 1.0}));
    check(E.intersect(I).dim() == 2, b + ": with an interval");
    check(E.intersect(E).dim() == 2, b + ": with itself");
    check(E.intersect(Interval::empty(2)).dim() == 2, b + ": with the empty interval");
    // random sets: the result is the empty set of the same dimension, also through the registry
    Rng rng(11);
    for (int trial = 0; trial < 10; ++trial) {
        const Zonotope Z = Zonotope::generate_random(rng, 2, std::nullopt, 4);
        const Set R = intersect(E, Z);
        check(R.is<EmptySet>() && R.as<EmptySet>().dim() == 2, b + ": random zonotope");
        check(intersect(Z, E).is<EmptySet>(), b + ": the other order of the operands");
    }
}

/// A set of another dimension is refused; with the checks off the result is the same.
void checks_and_their_switch() {
    const EmptySet E(2);
    const Interval I3(test::vec({0.0, 0.0, 0.0}), test::vec({1.0, 1.0, 1.0}));
    check(test::raises([&] { E.intersect(I3); }, Error::dimension_mismatch),
          "intersect: an interval of 3 dimensions");
    ChecksScope off(false);
    check(E.intersect(I3).dim() == 2, "intersect: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(the_intersection_is_empty);
    checks_and_their_switch();
    return test::finish("empty_set intersect");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
