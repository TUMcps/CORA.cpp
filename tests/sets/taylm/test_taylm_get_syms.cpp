// test_taylm_get_syms - Taylm get_syms: the polynomial part as an expression
//
// The expression of 2 + a_0 a_1^2 evaluates to the polynomial at a point, the remainder left out;
// a model without terms is the expression 0.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@taylm/getSyms.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "testing.h"

#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::tensor;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. 2 + a_0 a_1^2 with a remainder [-1, 1]: the polynomial at (0.5, -2) is 4
    const std::vector<Taylm> a = Taylm::from_interval(Interval(vec({-1.0, -1.0}), vec({1.0, 1.0})));
    const Taylm T = a[0].times(a[1].power(2)).plus(Taylm::from_range(1.0, 3.0, 2));
    const Expr p = T.get_syms();
    check(close(p.eval({0.5, -2.0}), 4.0), "get_syms: the polynomial at a point");
    check(Taylm::constant(0.0, 2).get_syms().is_zero(), "get_syms: no terms");

    // 2. the checks off
    ChecksScope off(false);
    check(close(T.get_syms().eval({0.0, 0.0}), 2.0), "get_syms: valid with checks off");
    return test::finish("taylm get_syms");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
