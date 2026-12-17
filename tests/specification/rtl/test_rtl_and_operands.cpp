// test_rtl_and_operands - the conjunction of two formulas of reachset temporal logic

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@rtl/rtl.m
// CORA: specification/@rtl/and.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/rtl.h"
#include "cora/specification/stl.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The conjunction keeps its operands in order; a wrong operand is refused where it is made.
void run(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    const Stl p = x[0] < 5.0, q = x[1] > 0.0;
    const Rtl a(p), c(q);
    check(a.kind() == RtlKind::all && a.formula().isequal(p), b + ": all holds its formula");
    // and_ and & build the same node
    const Rtl conj = a.and_(c);
    check(conj.kind() == RtlKind::and_ && conj.lhs().formula().isequal(p) &&
              conj.rhs().formula().isequal(q) && (a & c).to_string() == conj.to_string(),
          b + ": and");
    // a shift that is no multiple of 1/2 fails before the conjunction is built
    check(test::raises([&] { (void)a.and_(c.next(0.3)); }, Error::wrong_value),
          b + ": a wrong operand");
    ChecksScope off(false);
    check(a.and_(c.next(1)).rhs().time() == 1, b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_rtl_and_operands");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
