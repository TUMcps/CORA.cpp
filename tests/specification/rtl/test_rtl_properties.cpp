// test_rtl_properties - random formulas of reachset temporal logic keep their parts

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@rtl/rtl.m
// CORA: specification/@rtl/and.m
// CORA: specification/@rtl/or.m
// CORA: specification/@rtl/next.m
// CORA: specification/@rtl/disp.m
// PROPERTY: specification/@rtl/rtl.m
// PROPERTY: specification/@rtl/and.m
// PROPERTY: specification/@rtl/or.m
// PROPERTY: specification/@rtl/next.m
// PROPERTY: specification/@rtl/disp.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/specification/rtl.h"
#include "cora/specification/stl.h"
#include "testing.h"

#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random formula of the given depth over A(x1 < c) and A(x2 > c), with &, | and X by
/// multiples of 1/2.
Rtl random_rtl(Rng &rng, int depth) {
    const auto x = StlExpr::variables("x", 2);
    const std::vector<double> u = rng.uniform(3, 0.0, 1.0);
    if (depth == 0 || u[0] < 0.2) {
        return Rtl(u[1] < 0.5 ? x[0] < std::round(10 * u[2]) : x[1] > std::round(10 * u[2]));
    }
    const Rtl a = random_rtl(rng, depth - 1);
    if (u[1] < 0.35) {
        return a & random_rtl(rng, depth - 1);
    }
    if (u[1] < 0.7) {
        return a | random_rtl(rng, depth - 1);
    }
    return a.next(0.5 * std::floor(8 * u[2]));
}

/// Whether two formulas have the same tree.
bool same(const Rtl &a, const Rtl &b) {
    // the same kind, then the same parts
    if (a.kind() != b.kind()) {
        return false;
    }
    switch (a.kind()) {
    case RtlKind::all:
        return a.formula().isequal(b.formula());
    case RtlKind::next:
        return a.time() == b.time() && same(a.lhs(), b.lhs());
    default:
        return same(a.lhs(), b.lhs()) && same(a.rhs(), b.rhs());
    }
}

/// Property: and, or and next build the node of their kind over the operands, which the
/// accessors give back, and the text is that of the operands joined by the operator; a next by a
/// random multiple of 1/2 keeps the shift, any other shift is refused.
void run(const std::string &b) {
    Rng rng(71);
    bool parts = true, text = true, shifts = true;
    for (int trial = 0; trial < 60; ++trial) {
        // the conjunction and the disjunction of two random formulas
        const Rtl l = random_rtl(rng, 3), r = random_rtl(rng, 3);
        const Rtl c = l.and_(r), d = l.or_(r);
        parts = parts && c.kind() == RtlKind::and_ && same(c.lhs(), l) && same(c.rhs(), r) &&
                d.kind() == RtlKind::or_ && same(d.lhs(), l) && same(d.rhs(), r) &&
                same(l & r, c) && same(l | r, d);
        text = text && c.to_string() == "(" + l.to_string() + " & " + r.to_string() + ")" &&
               d.to_string() == "(" + l.to_string() + " | " + r.to_string() + ")";
        // a next by a multiple of 1/2, and one by a shift between two
        const double a = 0.5 * std::floor(rng.uniform(0.0, 20.0));
        const Rtl n = l.next(a);
        shifts = shifts && n.kind() == RtlKind::next && n.time() == a && same(n.lhs(), l);
        text = text && n.to_string().rfind("X[", 0) == 0 &&
               n.to_string().find("](" + l.to_string() + ")") != std::string::npos;
        const double off = a + 0.5 * rng.uniform(0.05, 0.95);
        shifts = shifts && test::raises([&] { (void)l.next(off); }, Error::wrong_value);
    }
    check(parts, b + ": the operands are kept");
    check(text, b + ": the text joins the operands");
    check(shifts, b + ": multiples of 1/2 are kept, others refused");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_rtl_properties");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
