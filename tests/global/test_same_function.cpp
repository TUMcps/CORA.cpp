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
    // multiplied out, also below another function
    const Expr square = pow(x + y, 2), sum = x * x + 2.0 * x * y + y * y;
    check(same_function(square, sum) && same_function(sin(square), sin(sum)), "a square");
    check(!same_function(square, sum + 1e-12), "a constant beside it");
    check(same_function(x / 4.0, x * 0.25) && !same_function(x / 10.0, x * 0.1), "a quotient");
    // what is not looked for
    check(!same_function(pow(sin(x), 2) + pow(cos(x), 2), Expr(1.0)), "sine and cosine");
    check(!same_function(x / y, x / y + 0.0 * y + 1.0), "a quotient of variables");
    check(opposite_function(x - y, y - x) && opposite_function(-sin(x), sin(x)), "opposite");
    check(!opposite_function(x - y, x - y) && opposite_function(x + -x, Expr(0.0)), "zero alone");
    // at tolerance 0 the lists are compared so, with a tolerance by values too
    check(tensor::isequal({square}, {sum}, 0.0) && !tensor::isequal({square}, {sum + 1e-12}, 0.0) &&
              tensor::isequal({square}, {sum + 1e-12}, 1e-9),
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
