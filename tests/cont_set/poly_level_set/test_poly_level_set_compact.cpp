// test_poly_level_set_compact - PolyLevelSet compact: equal exponent columns merged

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: unit test for PolyLevelSet::compact

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        // columns 0, 2, 3 share (1, 0); column 4 is constant (0, 0); column 5 is zero (2, 1)
        const Tensor a = Tensor::from_data({1.0, 0.5, 0.25, 4.0, 1.0, 0.0, //
                                            -1.0, 3.0, 0.125, 8.0, 2.0, 0.0},
                                           {2, 6});
        const Tensor rhs = Tensor::from_data({2.0, 5.0}, {2});
        const Exponents r = {{1, 0}, {0, 1}, {1, 0}, {1, 0}, {0, 0}, {2, 1}};
        const PolyLevelSet p(a, rhs, r, 2);
        const PolyLevelSet c = p.compact();
        check(c.num_rows() == 2 && c.num_monomials() == 4 && c.num_vars() == 2,
              b + ": compact reduces to distinct exponent columns");
        // equal columns merge into least index, summing last to first; constant and zero stay
        const Exponents expected_r = {{1, 0}, {0, 1}, {0, 0}, {2, 1}};
        check(c.exponents() == expected_r, b + ": exponent order preserves first occurrence");
        check(close(c.A(),
                    {5.25, 0.5, 1.0, 0.0, //
                     7.125, 3.0, 2.0, 0.0},
                    0),
              b + ": merged coefficients");
        check(close(c.b(), {2.0, 5.0}, 0), b + ": right-hand side unchanged");
        // verify right-to-left sum order: 1.0 + (-1e16 + 1e16) == 1.0 (not 0.0)
        const PolyLevelSet order(Tensor::from_data({1.0, -1e16, 1e16}, {1, 3}),
                                 Tensor::from_data({1.0}, {1}), {{1}, {1}, {1}}, 1);
        const PolyLevelSet order_c = order.compact();
        check(order_c.num_monomials() == 1 && order_c.A().data()[0] == 1.0,
              b + ": sums duplicate columns from last to first");
        // distinct exponents remain untouched
        const PolyLevelSet distinct(Tensor::from_data({2.0, 0.0}, {1, 2}),
                                    Tensor::from_data({1.0}, {1}), {{1}, {2}}, 1);
        check(distinct.compact().num_monomials() == 2,
              b + ": distinct columns and zero column stay");
        // empty system and zero-factor constant columns
        const PolyLevelSet empty = PolyLevelSet::none(rhs, 2).compact();
        check(empty.num_rows() == 0 && empty.num_monomials() == 0 && empty.num_vars() == 2,
              b + ": empty system stays empty");
        const PolyLevelSet zero_vars(Tensor::from_data({1.5, 2.5}, {1, 2}),
                                     Tensor::from_data({4.0}, {1}), {{}, {}}, 0);
        const PolyLevelSet zero_vars_c = zero_vars.compact();
        check(zero_vars_c.num_monomials() == 1 && zero_vars_c.A().data()[0] == 4.0,
              b + ": p == 0 merges duplicate empty columns");
    });

    // no error case: every valid system compacts

    ChecksScope off(false);
    const PolyLevelSet p(Tensor::from_data({1.0, 2.0}, {1, 2}), Tensor::from_data({3.0}, {1}),
                         {{1}, {1}}, 1);
    check(p.compact().num_monomials() == 1, "compact: valid with checks off");
    return test::finish("poly_level_set compact");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
