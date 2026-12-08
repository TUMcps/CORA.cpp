// test_poly_level_set_reindex_vars - PolyLevelSet reindex_vars: factor permutation and remapping

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: unit test for PolyLevelSet::reindex_vars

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
        // x_0^2 x_1 - 3 x_2 = 1 over 3 factors
        const PolyLevelSet p(Tensor::from_data({1.0, -3.0}, {1, 2}), Tensor::from_data({1.0}, {1}),
                             {{2, 1, 0}, {0, 0, 1}}, 3);
        // permutation f = {2, 0, 1}: new y_0 = x_2, y_1 = x_0, y_2 = x_1
        const PolyLevelSet perm = p.reindex_vars({2, 0, 1});
        check(perm.num_rows() == 1 && perm.num_monomials() == 2 && perm.num_vars() == 3,
              b + ": permutation preserves dimensions");
        check(close(perm.A(), {1.0, -3.0}, 0) && close(perm.b(), {1.0}, 0),
              b + ": coefficients and rhs unchanged");
        check(perm.exponents() == Exponents({{0, 2, 1}, {1, 0, 0}}),
              b + ": permuted exponent rows");
        // x = (1, -0.5, -0.5) satisfies p, so y = (-0.5, 1, -0.5) satisfies perm
        check(perm.contains(Tensor::from_data({-0.5, 1.0, -0.5}, {1, 3})),
              b + ": permuted point accepted");
        check(!perm.contains(Tensor::from_data({1.0, -0.5, -0.5}, {1, 3})),
              b + ": unpermuted point rejected");
        // a subset f = {0, 2} drops factor 1, which no monomial of this system reads
        const PolyLevelSet unused(Tensor::from_data({1.0, -3.0}, {1, 2}),
                                  Tensor::from_data({1.0}, {1}), {{2, 0, 0}, {0, 0, 1}}, 3);
        const PolyLevelSet sub = unused.reindex_vars({0, 2});
        check(sub.num_vars() == 2 && sub.exponents() == Exponents({{2, 0}, {0, 1}}),
              b + ": subset of factors drops omitted exponent rows");
        // duplication f = {0, 0, 2}: copies factor 0 exponent to two slots
        const PolyLevelSet dup = unused.reindex_vars({0, 0, 2});
        check(dup.num_vars() == 3 && dup.exponents() == Exponents({{2, 2, 0}, {0, 0, 1}}),
              b + ": repeated index duplicates exponent row");
        // empty f yields 0 factors with empty exponent columns, if no monomial reads a factor
        const PolyLevelSet constant(Tensor::from_data({1.0, -3.0}, {1, 2}),
                                    Tensor::from_data({1.0}, {1}), {{0, 0, 0}, {0, 0, 0}}, 3);
        const PolyLevelSet zero_f = constant.reindex_vars({});
        check(zero_f.num_vars() == 0 && zero_f.exponents() == Exponents({{}, {}}),
              b + ": empty f yields zero vars");
    });

    const PolyLevelSet p(Tensor::from_data({1.0, -3.0}, {1, 2}), Tensor::from_data({1.0}, {1}),
                         {{2, 1, 0}, {0, 0, 1}}, 3);
    // dropping a factor that a monomial reads would change the polynomial: x_0^2 x_1 reads factor 1
    check(test::raises([&] { (void)p.reindex_vars({0, 2}); }, Error::wrong_value),
          "reindex_vars: a dropped factor that a monomial reads");
    check(test::raises([&] { (void)p.reindex_vars({}); }, Error::wrong_value),
          "reindex_vars: no factor at all, though monomials read some");
    check(test::raises([&] { (void)p.reindex_vars({0, 3}); }, Error::wrong_value),
          "reindex_vars: index beyond p");
    check(test::raises([&] { (void)p.reindex_vars({-1}); }, Error::wrong_value),
          "reindex_vars: negative index");

    ChecksScope off(false);
    check(p.reindex_vars({2, 0, 1}).num_vars() == 3, "reindex_vars: valid with checks off");
    return test::finish("poly_level_set reindex_vars");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
