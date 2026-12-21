// test_stl_stream - the stream output of the formulas and the algebra of the comparisons
//
// The stream prints what to_string gives, for an expression, a formula and an interval; the dual of
// a comparison is its mirror (a < b is b > a), the negation its opposite (not a < b is a >= b),
// both are involutions, and a comparison that is none of the four is refused.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA.cpp only: the printing of a formula is not part of CORA's stl class.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

#include <array>
#include <sstream>
#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The stream of an expression, a formula and an interval is their text.
void streams() {
    const auto x = StlExpr::variables("x", 2);
    const StlExpr e = x[0] + 2.0 * x[1];
    const Stl phi = (e < 3.0).implies(e > -1.0).globally(StlInterval(0, 2));
    const StlInterval I(1, 2, false, true);
    std::ostringstream a, b, c;
    a << e;
    b << phi;
    c << I;
    check(a.str() == e.to_string(), "the stream of an expression");
    check(b.str() == phi.to_string(), "the stream of a formula");
    check(c.str() == I.to_string(), "the stream of an interval");
}

/// The dual mirrors and the negation inverts, both twice are the comparison; others are refused.
void comparisons() {
    const std::array<StlCmp, 4> all = {StlCmp::lt, StlCmp::le, StlCmp::gt, StlCmp::ge};
    for (const StlCmp op : all) {
        check(stl_cmp_dual(stl_cmp_dual(op)) == op, "the dual twice");
        check(stl_cmp_negate(stl_cmp_negate(op)) == op, "the negation twice");
        check(stl_cmp_dual(op) != op && stl_cmp_negate(op) != op &&
                  stl_cmp_negate(op) != stl_cmp_dual(op),
              "the dual and the negation change the comparison, and differ");
    }
    check(stl_cmp_dual(StlCmp::lt) == StlCmp::gt && stl_cmp_negate(StlCmp::lt) == StlCmp::ge,
          "a < b is b > a, and not a < b is a >= b");
    check(test::raises([] { (void)stl_cmp_dual(static_cast<StlCmp>(9)); }, Error::report_to_dev),
          "an unknown comparison, the dual");
    check(test::raises([] { (void)stl_cmp_negate(static_cast<StlCmp>(9)); }, Error::report_to_dev),
          "an unknown comparison, the negation");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    streams();
    comparisons();
    return test::finish("stl stream and comparisons");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
