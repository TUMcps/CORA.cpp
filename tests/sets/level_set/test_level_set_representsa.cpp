// test_level_set_representsa - the empty and the full level set, by interval evaluation

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@levelSet/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/sets/level_set/level_set.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x^2 + 1 <= 0 is empty and x^2 >= 0 is everything; x <= 0 is neither. The product x x is not seen
/// to be a square, so that its answer is not certain.
void by_hand() {
    const Expr x = Expr::var(0), y = Expr::var(1);
    const Expr square = pow(x, 2), positive = square + 1.0;
    check(LevelSet(positive, 2, CompOp::le).representsa("emptySet"), "x^2 + 1 <= 0");
    check(LevelSet(positive, 2, CompOp::eq).representsa("emptySet"), "x^2 + 1 == 0");
    check(LevelSet(square, 2, CompOp::lt).representsa("emptySet"), "x^2 < 0");
    check(!LevelSet(square, 2, CompOp::le).representsa("emptySet"), "x^2 <= 0 is the line x = 0");
    check(LevelSet(-1.0 * square, 2, CompOp::le).representsa("fullspace"), "-x^2 <= 0");
    check(!LevelSet(-1.0 * square, 2, CompOp::lt).representsa("fullspace"), "-x^2 < 0");
    check(!LevelSet(x + y, 2, CompOp::le).representsa("fullspace") &&
              !LevelSet(x + y, 2, CompOp::le).representsa("emptySet"),
          "x + y <= 0");
    check(!LevelSet(x * x + 1.0, 2, CompOp::le).representsa("emptySet"), "x x + 1 <= 0");
    // no certain answer: the evaluation of x + (-x) over R is not a number
    check(!LevelSet(x + (-x) + 1.0, 2, CompOp::le).representsa("fullspace"), "x + (-x) + 1 <= 0");
    // every constraint has to fail or to hold
    const LevelSet mixed({x, positive}, 2, {CompOp::le, CompOp::le});
    check(!mixed.representsa("fullspace"), "one constraint cuts");
    check(LevelSet({positive, positive}, 2, {CompOp::le, CompOp::eq}).representsa("emptySet"),
          "both fail");
    check(LevelSet::empty(2).representsa("emptySet") && LevelSet::inf(2).representsa("fullspace"),
          "the constructors");
}

/// The types that need no evaluation, the refusals and the checks off.
void other_types() {
    const LevelSet L(Expr::var(0), 1, CompOp::le);
    check(L.representsa("levelSet") && !L.representsa("probZonotope"), "levelSet, probZonotope");
    check(test::raises([&] { L.representsa("polytope"); }, Error::not_supported, "polytope"),
          "polytope");
    check(test::throws([&] { L.representsa("emptySet", -1.0); }), "a negative tolerance");
    ChecksScope off(false);
    check(L.representsa("levelSet"), "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    by_hand();
    other_types();
    return test::finish("level_set representsa");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
