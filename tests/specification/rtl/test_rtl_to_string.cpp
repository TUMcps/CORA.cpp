// test_rtl_to_string - the text of a formula of reachset temporal logic

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@rtl/disp.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/rtl.h"
#include "cora/specification/stl.h"
#include "testing.h"

#include <sstream>
#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The text of each node, also through <<.
void run(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    const Rtl a(x[0] < 5.0), c(x[1] > 0.0);
    const Rtl n = a.next(1.5);
    check(n.to_string() == "X[1.5](A(x1 < 5))", b + ": text of next, got " + n.to_string());
    check((n & c).to_string() == "(X[1.5](A(x1 < 5)) & A(x2 > 0))", b + ": text of and");
    std::ostringstream os;
    os << (a | c);
    check(os.str() == "(A(x1 < 5) | A(x2 > 0))", b + ": printed, got " + os.str());
    ChecksScope off(false);
    check(a.to_string() == "A(x1 < 5)", b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_rtl_to_string");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
