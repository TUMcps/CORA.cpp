// test_poly_level_set_and_rows - PolyLevelSet and_rows: stacked equations over both monomial lists

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: unit test for PolyLevelSet::and_rows

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/global/error.h"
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
        // p1: 2 x_0 - x_1^2 = 1; p2: x_0 x_1 + 3 x_0 = 4, -x_0 + 2 x_1 = 1
        const PolyLevelSet p1(Tensor::from_data({2.0, -1.0}, {1, 2}), Tensor::from_data({1.0}, {1}),
                              {{1, 0}, {0, 2}}, 2);
        const PolyLevelSet p2(Tensor::from_data({1.0, 3.0, 0.0, 0.0, -1.0, 2.0}, {2, 3}),
                              Tensor::from_data({4.0, 1.0}, {2}), {{1, 1}, {1, 0}, {0, 1}}, 2);
        const PolyLevelSet c = p1.and_rows(p2);
        check(c.num_rows() == 3 && c.num_monomials() == 5 && c.num_vars() == 2,
              b + ": row, monomial and factor counts");
        // block-diagonal coefficients, stacked rhs, concatenated unmerged exponents
        check(close(c.A(),
                    {2.0, -1.0, 0.0, 0.0, 0.0, //
                     0.0, 0.0, 1.0, 3.0, 0.0,  //
                     0.0, 0.0, 0.0, -1.0, 2.0},
                    0),
              b + ": block diagonal coefficients");
        check(c.A().shape() == Shape({3, 5}) && close(c.b(), {1.0, 4.0, 1.0}, 0),
              b + ": stacked right-hand side");
        const Exponents expected_r = {{1, 0}, {0, 2}, {1, 1}, {1, 0}, {0, 1}};
        check(c.exponents() == expected_r, b + ": concatenated exponent columns");
        // (1, 1) satisfies both systems, whereas (1, -1) satisfies only p1
        check(c.contains(Tensor::from_data({1.0, 1.0}, {1, 2})), b + ": shared point inside");
        check(!c.contains(Tensor::from_data({1.0, -1.0}, {1, 2})),
              b + ": point violating second system");
        // joining with an empty constraint system on the same factors keeps the rows
        const PolyLevelSet empty = PolyLevelSet::none(p1.b(), 2);
        const PolyLevelSet right = p1.and_rows(empty);
        const PolyLevelSet left = empty.and_rows(p1);
        check(right.num_rows() == 1 && right.num_monomials() == 2 &&
                  close(right.A(), {2.0, -1.0}, 0) && close(right.b(), {1.0}, 0),
              b + ": and_rows with none on the right");
        check(left.num_rows() == 1 && left.num_monomials() == 2 &&
                  close(left.A(), {2.0, -1.0}, 0) && close(left.b(), {1.0}, 0),
              b + ": and_rows with none on the left");
    });

    // mismatched factor counts with monomials trigger constructor check
    const PolyLevelSet p1(Tensor::from_data({1.0}, {1, 1}), Tensor::from_data({0.0}, {1}), {{1, 0}},
                          2);
    const PolyLevelSet p_other(Tensor::from_data({1.0}, {1, 1}), Tensor::from_data({0.0}, {1}),
                               {{1, 0, 0}}, 3);
    check(test::raises([&] { (void)p1.and_rows(p_other); }, Error::wrong_input_in_constructor),
          "and_rows: mismatched num_vars with monomials");

    ChecksScope off(false);
    const PolyLevelSet p_same(Tensor::from_data({2.0}, {1, 1}), Tensor::from_data({1.0}, {1}),
                              {{0, 1}}, 2);
    check(p1.and_rows(p_same).num_rows() == 2, "and_rows: valid with checks off");
    return test::finish("poly_level_set and_rows");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
