// test_four_valued_from_bool - the four-valued value of a Boolean value

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/fourValued.m:fromBool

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


/// true and false map to true_ and false_ (CORA's test).
void run(const std::string &b) {
    check(four_valued::from_bool(true) == FourValued::true_ &&
              four_valued::from_bool(false) == FourValued::false_,
          b + ": fromBool");
    // an invalid input is refused
    check(test::raises([] { and_(four_valued::from_bool(true), static_cast<FourValued>(4)); },
                       Error::wrong_value),
          b + ": combined with no four-valued value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(four_valued::from_bool(false) == FourValued::false_, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_four_valued_from_bool");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
