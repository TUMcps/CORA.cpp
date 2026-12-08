// test_empty_set_interval - EmptySet interval: the empty interval of the same dimension

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@emptySet/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void the_hull_is_the_empty_interval(const std::string &b) {
    const Interval I = EmptySet(3).interval();
    check(I.is_empty() && I.dim() == 3, b + ": empty, 3 dimensions");
    check(Set(EmptySet(2))->interval().dim() == 2, b + ": through a Set");
}

/// interval takes no input to refuse; with the checks off the result is the same.
void checks_and_their_switch() {
    ChecksScope off(false);
    check(EmptySet(2).interval().is_empty(), "interval: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(the_hull_is_the_empty_interval);
    checks_and_their_switch();
    return test::finish("empty_set interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
