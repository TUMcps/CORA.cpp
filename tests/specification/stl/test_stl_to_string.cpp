// test_stl_to_string - the text of a formula

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/disp.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


/// The text of a formula.
void run(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    const Stl p = x[0] < 5.0, q = x[1] >= 0.0;

    check(p.to_string() == "x1 < 5" && q.to_string() == "x2 >= 0", b + ": comparisons");
    check((2.0 * x[0] + x[1] - 3.5).le(1.0).to_string() == "2*x1 + x2 - 3.5 <= 1", b + ": sums");
    check((x[0] - x[1] >= 0.0).to_string() == "x1 - x2 >= 0", b + ": difference");
    check((p & q).to_string() == "((x1 < 5) & (x2 >= 0))", b + ": and");
    check((p | q.finally(StlInterval(0, 2))).to_string() == "((x1 < 5) | F[0, 2](x2 >= 0))",
          b + ": or");
    check((~p).to_string() == "~(x1 < 5)" && (~p.next(1)).to_string() == "~X[1, 1](x1 < 5)",
          b + ": not");
    check(p.until(q, StlInterval(1, 3)).to_string() == "((x1 < 5) U[1, 3] (x2 >= 0))",
          b + ": until");
    check(p.release(q, StlInterval(1, 3)).to_string() == "((x1 < 5) R[1, 3] (x2 >= 0))",
          b + ": release");
    check(p.finally(StlInterval(0, 1)).until(q.next(1), StlInterval(0, 2)).to_string() ==
              "(F[0, 1](x1 < 5) U[0, 2] X[1, 1](x2 >= 0))",
          b + ": until of temporal operators");
    // the brackets of the expressions: what the text says is what was built
    const auto y = StlExpr::variables("x", 3);
    check((y[0] - (y[1] - y[2])).le(1.0).to_string() == "x1 - (x2 - x3) <= 1", b + ": a - (b - c)");
    check((y[0] - y[1] - y[2]).le(1.0).to_string() == "x1 - x2 - x3 <= 1", b + ": a - b - c");
    check((y[0] * (y[1] + y[2])).le(1.0).to_string() == "(x2 + x3)*x1 <= 1", b + ": a*(b + c)");
    check(((y[0] + y[1]) * y[2] - (y[0] + y[1])).le(1.0).to_string() ==
              "x3*(x1 + x2) - (x1 + x2) <= 1",
          b + ": products of sums");
    check((y[0] + y[1] + y[2]).le(1.0).to_string() == "x1 + x2 + x3 <= 1", b + ": a + b + c");
    check(Stl(true).to_string() == "true" && (~Stl(false)).to_string() == "~false",
          b + ": constants");
    check(p.globally(StlInterval(0, 2)).to_string() == "G[0, 2](x1 < 5)", b + ": globally");
    {
        ChecksScope off(false);
        check(p.to_string() == "x1 < 5", b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_to_string");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
