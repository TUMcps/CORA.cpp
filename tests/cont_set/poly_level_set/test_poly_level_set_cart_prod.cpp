// test_poly_level_set_cart_prod - PolyLevelSet cart_prod: systems on disjoint factor blocks

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: unit test for PolyLevelSet::cart_prod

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
        // p1 (2 vars): x_0 - 2 x_1^2 = 0.5; p2 (1 var): 3 y_0 = 1.5, -y_0 = -0.5
        const PolyLevelSet p1(Tensor::from_data({1.0, -2.0}, {1, 2}), Tensor::from_data({0.5}, {1}),
                              {{1, 0}, {0, 2}}, 2);
        const PolyLevelSet p2(Tensor::from_data({3.0, -1.0}, {2, 1}),
                              Tensor::from_data({1.5, -0.5}, {2}), {{1}}, 1);
        const PolyLevelSet c = p1.cart_prod(p2);
        check(c.num_rows() == 3 && c.num_monomials() == 3 && c.num_vars() == 3,
              b + ": row, monomial and factor counts");
        // block-diagonal A, stacked b, block-padded exponent columns
        check(close(c.A(),
                    {1.0, -2.0, 0.0, //
                     0.0, 0.0, 3.0,  //
                     0.0, 0.0, -1.0},
                    0),
              b + ": block diagonal coefficients");
        check(c.A().shape() == Shape({3, 3}) && close(c.b(), {0.5, 1.5, -0.5}, 0),
              b + ": stacked right-hand side");
        const Exponents expected_r = {{1, 0, 0}, {0, 2, 0}, {0, 0, 1}};
        check(c.exponents() == expected_r, b + ": block-padded exponent columns");
        // (1.0, 0.5, 0.5) satisfies both blocks; flipping either block fails
        check(c.contains(Tensor::from_data({1.0, 0.5, 0.5}, {1, 3})),
              b + ": point satisfying both blocks");
        check(!c.contains(Tensor::from_data({1.0, 0.5, -0.5}, {1, 3})),
              b + ": point violating second block");
        check(!c.contains(Tensor::from_data({0.0, 0.5, 0.5}, {1, 3})),
              b + ": point violating first block");
        // Cartesian product with an empty constraint system pads exponents with zeros
        const PolyLevelSet empty2 = PolyLevelSet::none(p1.b(), 2);
        const PolyLevelSet pad_r = p1.cart_prod(empty2);
        const PolyLevelSet pad_l = empty2.cart_prod(p2);
        check(pad_r.num_rows() == 1 && pad_r.num_vars() == 4 &&
                  pad_r.exponents() == Exponents({{1, 0, 0, 0}, {0, 2, 0, 0}}),
              b + ": cart_prod with none on right");
        check(pad_l.num_rows() == 2 && pad_l.num_vars() == 3 &&
                  pad_l.exponents() == Exponents({{0, 0, 1}}),
              b + ": cart_prod with none on left");
    });

    // mismatched dtypes are rejected by Tensor::concat
    const PolyLevelSet p_f64(Tensor::from_data({1.0}, {1, 1}), Tensor::from_data({0.0}, {1}), {{1}},
                             1);
    const PolyLevelSet p_f32(Tensor::from_data({1.0}, {1, 1}, "", DType::float32),
                             Tensor::from_data({0.0}, {1}, "", DType::float32), {{1}}, 1);
    check(test::raises([&] { (void)p_f64.cart_prod(p_f32); }, Error::wrong_value),
          "cart_prod: mismatched tensor dtype");

    ChecksScope off(false);
    check(p_f64.cart_prod(p_f64).num_vars() == 2, "cart_prod: valid with checks off");
    return test::finish("poly_level_set cart_prod");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
