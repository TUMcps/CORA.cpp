// test_same_function - functions that are certainly the same or opposite, checked by hand
//
// See also: tensor::same_function, tensor::opposite_function

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/set.h"
#include "global/expr/same_function.h"
#include "testing.h"

using namespace cora;
using cora::sets::CompOp;
using cora::sets::LevelSet;
using cora::tensor::Expr;
using cora::tensor::opposite_function;
using cora::tensor::same_function;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    const Expr x = Expr::var(0), y = Expr::var(1);
    const auto same = [](const Expr &f, const Expr &g) { return same_function(f, g, 0.0); };
    const auto opposite = [](const Expr &f, const Expr &g) { return opposite_function(f, g, 0.0); };
    // multiplied out, also below another function and with other functions in the terms
    const Expr square = pow(x + y, 2), sum = x * x + 2.0 * x * y + y * y;
    check(same(square, sum) && same(sin(square), sin(sum)), "a square");
    check(!same(square, sum + 1e-12), "a constant beside it");
    check(same(x / 4.0, x * 0.25) && !same(x / 10.0, x * 0.1), "a quotient");
    check(same(sin(x) + y, y + sin(x)) && !same(sin(x) + y, y + cos(x)), "in another order");
    check(same(pow(sin(square) + y, 2), y * y + sin(sum) * (sin(sum) + 2.0 * y)), "terms of sines");
    check(same(x / y + sin(x / (y + 1.0)), sin(x / (1.0 + y)) + x / y), "quotients");
    // what is not looked for
    check(!same(pow(sin(x), 2) + pow(cos(x), 2), Expr(1.0)), "sine and cosine");
    check(!same(x / y, x / y + 0.0 * y + 1.0), "a quotient of variables");
    check(opposite(x - y, y - x) && opposite(-sin(x), sin(x)), "opposite");
    check(!opposite(x - y, x - y) && opposite(x + -x, Expr(0.0)), "zero alone");
    // the numbers up to a tolerance, absolutely or relatively, a missing term as 0
    check(same_function(square, sum + 1e-12, 1e-9) && !same_function(square, sum + 1e-6, 1e-9),
          "a missing term");
    check(same_function(1e6 * x, (1e6 + 1e-6) * x, 1e-9) &&
              !same_function(1e6 * x, (1e6 + 1e-2) * x, 1e-9),
          "a large coefficient");
    check(same_function(sin(x * 0.1) + y, y + sin(x / 10.0), 1e-9) &&
              !same_function(sin(x * 0.1) + y, y + sin(x * 0.11), 1e-9),
          "a number below another function");
    // the lists are compared so
    check(tensor::isequal({square}, {sum}, 0.0) && !tensor::isequal({square}, {sum + 1e-12}, 0.0) &&
              tensor::isequal({square}, {sum + 1e-12}, 1e-9) &&
              !tensor::isequal({square}, {sum, sum}, 1e-9),
          "isequal");
    const LevelSet disk(square - 1.0, 2, CompOp::le);
    check(LevelSet({square - 1.0, 1.0 - sum}, 2, {CompOp::le, CompOp::le})
                  .compact("all", 0.0)
                  .as<LevelSet>()
                  .isequal(LevelSet(sum - 1.0, 2, CompOp::eq), 0.0) &&
              !disk.isequal(LevelSet(sum, 2, CompOp::le), 0.0),
          "level sets");
    return test::finish("same function");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
