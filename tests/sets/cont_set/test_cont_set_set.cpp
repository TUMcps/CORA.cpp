// test_cont_set_set - Set::is and Set::as tell two user-defined set classes apart
//
// A class outside the registry has ClassId::custom: `is<A>()` must not accept a B.
//
// Syntax:
//           test_cont_set_set

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the type test of the generic set handle

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "testing.h"
#include "unregistered_set.h"

using namespace cora;
using namespace cora::sets;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
class SetA : public test::UnregisteredSet {
  public:
    static constexpr ClassId kClassId = ClassId::custom;
};

class SetB : public test::UnregisteredSet {
  public:
    static constexpr ClassId kClassId = ClassId::custom;
};

/// A is an A and not a B, and as<B> of an A is refused.
void two_custom_classes() {
    // the two handles
    const Set a{SetA()}, b{SetB()};
    test::check(a.is<SetA>() && !a.is<SetB>(), "an A is no B");
    test::check(b.is<SetB>() && !b.is<SetA>(), "a B is no A");
    // the cast of the wrong class
    bool refused = false;
    try {
        (void)a.as<SetB>();
    } catch (const Error &e) {
        refused = e.id() == Error::wrong_value;
    }
    test::check(refused, "as<B> of an A raises");
    test::check(a.as<SetA>().dim() == 2, "as<A> of an A works");
}
} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    two_custom_classes();
    return test::finish("set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
