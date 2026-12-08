// test_empty_set_volume - EmptySet volume: 0

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/volume_.m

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

void the_volume_is_zero(const std::string &b) {
    for (const int64_t n : {0, 1, 7}) {
        check(EmptySet(n).volume() == 0.0, b + ": dimension " + std::to_string(n));
    }
}

/// volume takes no input to refuse; with the checks off the answer is the same.
void checks_and_their_switch() {
    ChecksScope off(false);
    check(EmptySet(2).volume() == 0.0, "volume: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(the_volume_is_zero);
    checks_and_their_switch();
    return test::finish("empty_set volume");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
