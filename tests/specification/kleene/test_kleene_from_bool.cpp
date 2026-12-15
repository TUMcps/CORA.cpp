// test_kleene_from_bool - the Kleene value of a Boolean value

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/kleene.m:fromBool

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/kleene.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


/// true and false map to true_ and false_ (CORA's test).
void run(const std::string &b) {
    check(kleene::from_bool(true) == Kleene::true_ && kleene::from_bool(false) == Kleene::false_,
          b + ": fromBool");
    // an invalid input is refused
    check(test::raises([] { and_(kleene::from_bool(true), static_cast<Kleene>(3)); },
                       Error::wrong_value),
          b + ": combined with no Kleene value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(kleene::from_bool(true) == Kleene::true_, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_kleene_from_bool");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
