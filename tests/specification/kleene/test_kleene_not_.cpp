// test_kleene_not_ - the negation of a Kleene value

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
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


/// The negation swaps true and false and keeps unknown (CORA's test); it is an involution.
void run(const std::string &b) {
    const Kleene tt = Kleene::true_, uu = Kleene::unknown, ff = Kleene::false_;
    check(not_(tt) == ff && not_(uu) == uu && not_(ff) == tt, b + ": not");
    check(not_(not_(uu)) == uu && not_(not_(tt)) == tt, b + ": involution");
    // an invalid input is refused
    check(test::raises([] { not_(static_cast<Kleene>(4)); }, Error::wrong_value),
          b + ": no Kleene value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(not_(ff) == tt, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_kleene_not_");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
