// test_stl_is_predicate - whether a formula is a conjunction of comparisons

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/isPredicate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl.h"
#include "stl_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


/// Whether a formula is a conjunction of comparisons.
void run(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    const Stl p = x[0] < 5.0, q = x[1] >= 0.0;

    check(p.is_predicate() && (p & q).is_predicate() && ((p & q) & p).is_predicate(), b + ": yes");
    check(!(p | q).is_predicate() && !(~p).is_predicate() && !Stl(true).is_predicate(), b + ": no");
    check(!p.finally(StlInterval(0, 2)).is_predicate() && !(p & p.next(1)).is_predicate(),
          b + ": temporal");
    {
        ChecksScope off(false);
        check(p.is_predicate(), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_is_predicate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
