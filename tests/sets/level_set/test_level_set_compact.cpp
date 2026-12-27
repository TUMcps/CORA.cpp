// test_level_set_compact - compact of level sets
//
// The pairs that compact merges: the same function and opposite functions.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@levelSet/compact_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/set.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using tensor::Expr;

/// The level set of two constraints in the plane.
LevelSet pair(const Expr &f, CompOp a, const Expr &g, CompOp b) { return {{f, g}, 2, {a, b}}; }

/// The comparison of the one constraint that compact leaves of f and g.
CompOp merged(const Expr &f, CompOp a, const Expr &g, CompOp b) {
    const Set S = pair(f, a, g, b).compact();
    const auto &ls = S.as<LevelSet>();
    check(ls.num_equations() == 1, "compact: one constraint");
    return ls.comp_ops().front();
}

/// The pairs that become one.
void compare() {
    const Expr x = Expr::var(0), y = Expr::var(1);
    const CompOp le = CompOp::le, lt = CompOp::lt, eq = CompOp::eq;
    check(merged(x, le, x, le) == le && merged(x, le, x, eq) == eq && merged(x, le, x, lt) == lt,
          "compact: the same function");
    check(merged(x, le, -x, le) == eq && merged(x, eq, -x, le) == eq, "compact: opposite ones");
    const auto empty = [](const LevelSet &ls) {
        return ls.compact().as<LevelSet>().isequal(LevelSet::empty(2));
    };
    check(empty(pair(x, lt, x, eq)) && empty(pair(x, lt, -x, le)), "compact: nothing is left");
    check(pair(x, le, y, le).compact().as<LevelSet>().num_equations() == 2,
          "compact: two functions stay");
    check(test::raises([&] { (void)pair(x, le, y, le).compact("zeros"); }, Error::wrong_value),
          "compact: only the method all");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    compare();
    ChecksScope off(false);
    check(LevelSet::inf(2).compact().as<LevelSet>().num_equations() == 1, "compact, checks off");
    return test::finish("levelSet compact");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
