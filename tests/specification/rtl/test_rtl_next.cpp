// test_rtl_next - the shift of a formula of reachset temporal logic by half steps

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@rtl/next.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/rtl.h"
#include "cora/specification/stl.h"
#include "testing.h"

#include <limits>
#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Shifts by multiples of 1/2, and the invalid shifts.
void run(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    const Rtl a(x[0] < 5.0);
    const Rtl n = a.next(1.5);
    check(n.kind() == RtlKind::next && n.time() == 1.5 && n.lhs().formula().isequal(a.formula()),
          b + ": next");
    check(a.next(0).time() == 0, b + ": next by 0");
    // the invalid shifts are refused
    check(test::raises([&] { (void)a.next(0.3); }, Error::wrong_value), b + ": 0.3 is no step");
    check(test::raises([&] { (void)a.next(-1); }, Error::wrong_value), b + ": negative");
    check(test::raises([&] { (void)a.next(std::numeric_limits<double>::infinity()); },
                       Error::wrong_value),
          b + ": infinite");
    ChecksScope off(false);
    check(a.next(2).time() == 2, b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_rtl_next");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
