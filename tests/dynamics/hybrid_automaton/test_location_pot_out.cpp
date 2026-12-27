// test_location_pot_out - the reachable sets cut to the invariant

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@location/potOut.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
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

/// A location with the invariant x <= 2 and x' = 1.
dynamics::Location location() {
    return {"a",
            dynamics::Region(Polytope(Tensor({{1.0}}), Tensor({2.0}))),
            {},
            dynamics::LinearSys(Tensor({{0.0}}), Tensor({{1.0}}))};
}

/// The sets [0, 1], [1, 3] and [3, 4].
std::vector<Set> sets_of_time() {
    return {Zonotope(vec({0.5}), Tensor({{0.5}})), Zonotope(vec({2.0}), Tensor({{1.0}})),
            Zonotope(vec({3.5}), Tensor({{0.5}}))};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const std::vector<Set> cut = location().pot_out(sets_of_time(), {{1, 2}});
    check(cut.size() == 2, "the last set has left the invariant");
    check(cut.size() == 2 && test::close(test::support(*cut[1], {1.0}), 2.0), "cut at x = 2");
    check(cut.size() == 2 && test::close(test::support(*cut[0], {1.0}), 1.0), "not in a range");
    check(location().pot_out(sets_of_time(), {}).size() == 3, "no range");
    check(test::raises([] { location().pot_out(sets_of_time(), {{0, 3}}); }, Error::wrong_value),
          "a range past the sets");
    ChecksScope off(false);
    check(location().pot_out(sets_of_time(), {{0, 0}}).size() == 3, "with the checks off");
    return test::finish("location pot out");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
