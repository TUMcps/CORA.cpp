// test_level_set_isequal - isequal of level sets
//
// Constraints in another order, another comparison, other variables and another writing of one
// function.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@levelSet/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/registry.h"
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

/// isequal.
void compare() {
    const Expr x = Expr::var(0), y = Expr::var(1);
    const CompOp le = CompOp::le, lt = CompOp::lt, eq = CompOp::eq;
    // the order, the comparisons and the states count
    const LevelSet ls = pair(x * x, le, y, eq);
    check(ls.isequal(pair(y, eq, x * x, le)), "isequal: the order does not count");
    check(!ls.isequal(pair(x * x, lt, y, eq)), "isequal: the comparison counts");
    check(!ls.isequal(pair(y * y, le, x, eq)), "isequal: the variables keep their indices");
    check(!ls.isequal(LevelSet(x, 3, le)), "isequal: another dimension");
    check(LevelSet(x * (y + Expr(1.0)), 2, le).isequal(LevelSet(x * y + x, 2, le)),
          "isequal: the same function written differently");
    check(cora::sets::isequal(Set(ls), Set(ls)), "isequal: through the registry");
    check(test::raises([&] { (void)ls.isequal(ls, -1.0); }, Error::wrong_value),
          "isequal: a negative tol");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { compare(); });
    ChecksScope off(false);
    check(LevelSet::inf(2).isequal(LevelSet::inf(2)), "isequal with the checks off");
    return test::finish("levelSet isequal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
