// test_four_valued_not_ - the negation of a four-valued value

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/fourValued.m:not

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


/// The negation swaps true and false and keeps unknown and inconclusive (CORA's test).
void run(const std::string &b) {
    const FourValued tt = FourValued::true_, uu = FourValued::unknown, ff = FourValued::false_,
                     ii = FourValued::inconclusive;
    check(not_(tt) == ff && not_(uu) == uu && not_(ff) == tt && not_(ii) == ii, b + ": not");
    // an invalid input is refused
    check(test::raises([] { not_(static_cast<FourValued>(4)); }, Error::wrong_value),
          b + ": no four-valued value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(not_(ii) == ii, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_four_valued_not_");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
