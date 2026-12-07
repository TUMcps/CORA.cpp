// test_empty_set_ball_radius - EmptySet ball_radius: 0

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/radius.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void the_radius_is_zero(const std::string &b) {
    for (const int64_t n : {0, 1, 7}) {
        check(EmptySet(n).ball_radius() == 0.0, b + ": dimension " + std::to_string(n));
    }
}

/// radius takes no input to refuse; with the checks off the answer is the same.
void checks_and_their_switch() {
    ChecksScope off(false);
    check(EmptySet(2).ball_radius() == 0.0, "radius: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(the_radius_is_zero);
    checks_and_their_switch();
    return test::finish("empty_set radius");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
