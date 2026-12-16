// test_four_valued_from_kleene - the four-valued value of a Kleene value

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/fourValued.m:fromKleene

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


/// true_, unknown and false_ keep their meaning (CORA's test); a value outside Kleene is refused.
void run(const std::string &b) {
    check(from_kleene(Kleene::true_) == FourValued::true_ &&
              from_kleene(Kleene::unknown) == FourValued::unknown &&
              from_kleene(Kleene::false_) == FourValued::false_,
          b + ": fromKleene");
    // an invalid input is refused
    check(test::raises([] { from_kleene(static_cast<Kleene>(7)); }, Error::wrong_value),
          b + ": no Kleene value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(from_kleene(Kleene::unknown) == FourValued::unknown, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_four_valued_from_kleene");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
