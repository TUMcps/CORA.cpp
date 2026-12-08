// test_fullspace_is_bounded - fullspace is_bounded: only R^0 is bounded

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@fullspace/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/settings.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void is_bounded_only_in_r0() {
    check(!Fullspace(1).is_bounded() && !Fullspace(5).is_bounded(), "is_bounded: R^n is not");
    check(Fullspace(0).is_bounded(), "is_bounded: R^0 is");
}

/// is_bounded has no input to refuse; with the checks off the answer is the same.
void checks_and_their_switch() {
    ChecksScope off(false);
    check(!Fullspace(2).is_bounded(), "is_bounded: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    is_bounded_only_in_r0();
    checks_and_their_switch();
    return test::finish("fullspace is_bounded");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
