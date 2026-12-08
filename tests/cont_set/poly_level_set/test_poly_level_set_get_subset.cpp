// test_poly_level_set_get_subset - PolyLevelSet get_subset: binomial expansion of a factor

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: unit test for PolyLevelSet::get_subset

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
        // 2 x_0^2 + x_0 x_1 = 3 and -x_0 x_1 + x_1^2 = 0
        const PolyLevelSet p(Tensor::from_data({2.0, 1.0, 0.0, 0.0, -1.0, 1.0}, {2, 3}),
                             Tensor::from_data({3.0, 0.0}, {2}), {{2, 0}, {1, 1}, {0, 2}}, 2);
        // x_0 = 0.5 + 0.25 u_0 -> e_max = 2 gives 3 * 3 = 9 columns (monomial slower, power faster)
        const PolyLevelSet s = p.get_subset(0, 0.5, 0.25);
        check(s.num_rows() == 2 && s.num_monomials() == 9 && s.num_vars() == 2,
              b + ": expanded column count");
        check(close(s.A(),
                    {0.5, 0.5, 0.125, 0.5, 0.25, 0.0, 0.0, 0.0, 0.0, //
                     0.0, 0.0, 0.0, -0.5, -0.25, 0.0, 1.0, 0.0, 0.0},
                    0),
              b + ": exact binomial coefficients");
        check(close(s.b(), {3.0, 0.0}, 0), b + ": right-hand side preserved");
        const Exponents expected_r = {{0, 0}, {1, 0}, {2, 0}, {0, 1}, {1, 1},
                                      {2, 1}, {0, 2}, {1, 2}, {2, 2}};
        check(s.exponents() == expected_r, b + ": expanded exponent columns");
        // semantic check on 2 x_0^2 - x_1 = 0.5 with x_0 = 0.5 + 0.5 u_0
        const PolyLevelSet q(Tensor::from_data({2.0, -1.0}, {1, 2}), Tensor::from_data({0.5}, {1}),
                             {{2, 0}, {0, 1}}, 2);
        const PolyLevelSet qs = q.get_subset(0, 0.5, 0.5);
        // u_0 = 0 -> x_0 = 0.5, x_1 = 0; u_0 = -1 -> x_0 = 0, x_1 = -0.5; u_0 = 0.5 -> x_0 = 0.75
        check(qs.contains(Tensor::from_data({0.0, 0.0, -1.0, -0.5, 0.5, 0.625}, {3, 2})).all(),
              b + ": substituted points match original equations");
        check(!qs.contains(Tensor::from_data({0.5, 0.0}, {1, 2})),
              b + ": invalid point rejected after substitution");
        // fixing factor 0 with rad = 0 zeros positive powers of x_0
        const PolyLevelSet q_fixed = q.get_subset(0, 0.5, 0.0);
        check(q_fixed.contains(Tensor::from_data({0.8, 0.0, -0.7, 0.0}, {2, 2})).all(),
              b + ": rad = 0 makes equation independent of factor 0");
        // identity restriction [-1, 1] (cen = 0, rad = 1) keeps equation values
        const PolyLevelSet q_id = q.get_subset(0, 0.0, 1.0);
        check(q_id.contains(Tensor::from_data({0.5, 0.0, -0.5, 0.0}, {2, 2})).all(),
              b + ": identity substitution preserves solution set");
        // empty system stays empty
        const PolyLevelSet empty_s = PolyLevelSet::none(p.b(), 2).get_subset(0, 0.5, 0.5);
        check(empty_s.num_rows() == 0 && empty_s.num_monomials() == 0 && empty_s.num_vars() == 2,
              b + ": empty system");
    });

    const PolyLevelSet p(Tensor::from_data({2.0, -1.0}, {1, 2}), Tensor::from_data({0.5}, {1}),
                         {{2, 0}, {0, 1}}, 2);
    check(test::raises([&] { (void)p.get_subset(2, 0.5, 0.25); }, Error::wrong_value),
          "get_subset: k beyond p");
    check(test::raises([&] { (void)p.get_subset(-1, 0.5, 0.25); }, Error::wrong_value),
          "get_subset: negative k");

    ChecksScope off(false);
    check(p.get_subset(0, 0.5, 0.25).num_monomials() == 6, "get_subset: valid with checks off");
    return test::finish("poly_level_set get_subset");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
