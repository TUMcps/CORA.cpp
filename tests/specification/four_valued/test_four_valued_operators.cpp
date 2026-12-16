// test_four_valued_operators - the operators of four-valued values

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/fourValued.m:and
// CORA: specification/fourValued.m:or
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


/// &, | and ~ are and_, or_ and not_ (CORA's elementwise case).
void run(const std::string &b) {
    const FourValued tt = FourValued::true_, uu = FourValued::unknown, ff = FourValued::false_,
                     ii = FourValued::inconclusive;
    check((tt & ff) == ff && (ff & tt) == ff && (uu & ii) == ii && (ii & uu) == ii, b + ": and");
    check((tt | ff) == tt && (ff | tt) == tt && (uu | ii) == ii && (ii | uu) == ii, b + ": or");
    check((~ii) == ii && (~tt) == ff, b + ": not");
    // an invalid input is refused
    check(test::raises([] { return ~static_cast<FourValued>(9); }, Error::wrong_value),
          b + ": no four-valued value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check((tt | ii) == tt, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_four_valued_operators");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
