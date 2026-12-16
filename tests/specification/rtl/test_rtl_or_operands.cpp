// test_rtl_or_operands - the disjunction of two formulas of reachset temporal logic

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@rtl/or.m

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

/// The disjunction keeps its operands in order; a wrong operand is refused where it is made.
void run(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    const Rtl a(x[0] < 5.0), c(x[1] > 0.0);
    // or_ and | build the same node
    const Rtl disj = a.or_(c);
    check(disj.kind() == RtlKind::or_ && disj.lhs().formula().isequal(a.formula()) &&
              (a | c).to_string() == disj.to_string(),
          b + ": or");
    check(test::raises([&] { (void)a.or_(c.next(-1)); }, Error::wrong_value),
          b + ": a wrong operand");
    ChecksScope off(false);
    check(a.or_(c).kind() == RtlKind::or_, b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_rtl_or_operands");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
