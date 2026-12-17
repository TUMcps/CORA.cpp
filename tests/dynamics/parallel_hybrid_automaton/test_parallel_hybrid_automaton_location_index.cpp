// test_parallel_hybrid_automaton_location_index - the index of a location tuple
//
// The tuples of the thermostats are numbered with component 0 the fastest digit, every index once;
// tuples of another length or out of range are refused.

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

#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Component 0 the fastest digit, every index once.
void numbering() {
    const ParallelHybridAutomaton P = test::thermostats();
    check(P.location_index({0, 0}) == 0 && P.location_index({1, 0}) == 1 &&
              P.location_index({0, 1}) == 2 && P.location_index({1, 1}) == 3,
          "location_index: component 0 the fastest digit");
}

/// Wrong tuples are refused; with the checks off a valid one has the same index.
void checks() {
    const ParallelHybridAutomaton P = test::thermostats();
    check(test::raises([&] { (void)P.location_index({0}); }, Error::wrong_value) &&
              test::raises([&] { (void)P.location_index({0, 2}); }, Error::wrong_value) &&
              test::raises([&] { (void)P.location_index({-1, 0}); }, Error::wrong_value),
          "location_index: tuples of another length or out of range");
    ChecksScope off(false);
    check(P.location_index({1, 1}) == 3, "location_index: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    numbering();
    checks();
    return test::finish("parallel hybrid automaton: location_index");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
