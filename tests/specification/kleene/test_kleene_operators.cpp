// test_kleene_operators - the operators of Kleene values

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/kleene.m:and
// CORA: specification/kleene.m:or
// CORA: specification/kleene.m:not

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


/// &, | and ~ are and_, or_ and not_.
void run(const std::string &b) {
    const Kleene tt = Kleene::true_, uu = Kleene::unknown, ff = Kleene::false_;
    check((tt & uu) == uu && (uu | ff) == uu && (~tt) == ff && (~uu) == uu, b + ": operators");
    check((ff & uu) == ff && (tt | uu) == tt, b + ": dominating values");
    // an invalid input is refused
    check(test::raises([] { return Kleene::true_ & static_cast<Kleene>(3); }, Error::wrong_value),
          b + ": no Kleene value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check((tt & uu) == uu, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_kleene_operators");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
