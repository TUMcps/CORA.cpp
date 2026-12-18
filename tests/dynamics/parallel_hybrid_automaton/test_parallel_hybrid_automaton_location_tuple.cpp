// test_parallel_hybrid_automaton_location_tuple - the location tuple of an index
//
// location_tuple inverts location_index on every index of the thermostats; indices out of range are
// refused.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA numbers the tuples inside locationProduct and reach

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "parallel_hybrid_automaton_testing.h"
#include "testing.h"

#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The inverse of location_index.
void inverse() {
    const ParallelHybridAutomaton P = test::thermostats();
    bool ok = true;
    for (int64_t i = 0; i < P.number_of_locations(); ++i) {
        ok = ok && P.location_index(P.location_tuple(i)) == i;
    }
    check(ok && P.location_tuple(2) == std::vector<int64_t>{0, 1},
          "location_tuple: the inverse of location_index");
}

/// Indices out of range are refused; with the checks off a valid one has the same tuple.
void checks() {
    const ParallelHybridAutomaton P = test::thermostats();
    check(test::raises([&] { (void)P.location_tuple(4); }, Error::wrong_value) &&
              test::raises([&] { (void)P.location_tuple(-1); }, Error::wrong_value),
          "location_tuple: indices out of range");
    ChecksScope off(false);
    check(P.location_tuple(3) == std::vector<int64_t>{1, 1},
          "location_tuple: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    inverse();
    checks();
    return test::finish("parallel hybrid automaton: location_tuple");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
