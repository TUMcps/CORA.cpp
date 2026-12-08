// test_poly_level_set_copies - PolyLevelSet copies: replicated constraints on disjoint blocks

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: unit test for PolyLevelSet::copies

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
        // x_0 - x_1^2 = 0 over 2 factors
        const PolyLevelSet p(Tensor::from_data({1.0, -1.0}, {1, 2}), Tensor::from_data({0.0}, {1}),
                             {{1, 0}, {0, 2}}, 2);
        // zero copies produce an empty system with 0 factors
        const PolyLevelSet c0 = p.copies(0);
        check(c0.num_rows() == 0 && c0.num_monomials() == 0 && c0.num_vars() == 0 &&
                  c0.A().shape() == Shape({0, 0}) && c0.b().shape() == Shape({0}),
              b + ": zero copies");
        // one copy matches the original system
        const PolyLevelSet c1 = p.copies(1);
        check(c1.num_rows() == 1 && c1.num_monomials() == 2 && c1.num_vars() == 2 &&
                  close(c1.A(), {1.0, -1.0}, 0) && close(c1.b(), {0.0}, 0) &&
                  c1.exponents() == p.exponents(),
              b + ": single copy");
        // three copies replicate A, b and R across three 2-factor blocks
        const PolyLevelSet c3 = p.copies(3);
        check(c3.num_rows() == 3 && c3.num_monomials() == 6 && c3.num_vars() == 6,
              b + ": three copies dimensions");
        check(close(c3.A(),
                    {1.0, -1.0, 0.0, 0.0, 0.0, 0.0, //
                     0.0, 0.0, 1.0, -1.0, 0.0, 0.0, //
                     0.0, 0.0, 0.0, 0.0, 1.0, -1.0},
                    0),
              b + ": block diagonal coefficients");
        check(close(c3.b(), {0.0, 0.0, 0.0}, 0), b + ": replicated rhs");
        const Exponents expected_r = {{1, 0, 0, 0, 0, 0}, {0, 2, 0, 0, 0, 0}, {0, 0, 1, 0, 0, 0},
                                      {0, 0, 0, 2, 0, 0}, {0, 0, 0, 0, 1, 0}, {0, 0, 0, 0, 0, 2}};
        check(c3.exponents() == expected_r, b + ": block diagonal exponents");
        // (0.25, 0.5), (1, -1), (0, 0) all satisfy x_0 = x_1^2
        check(c3.contains(Tensor::from_data({0.25, 0.5, 1.0, -1.0, 0.0, 0.0}, {1, 6})),
              b + ": point satisfying all copies");
        check(!c3.contains(Tensor::from_data({0.25, 0.5, 1.0, -1.0, 0.1, 0.0}, {1, 6})),
              b + ": point failing third copy");
        // copies of an empty system scale the factor count without adding rows
        const PolyLevelSet empty3 = PolyLevelSet::none(p.b(), 2).copies(3);
        check(empty3.num_rows() == 0 && empty3.num_monomials() == 0 && empty3.num_vars() == 6,
              b + ": copies of empty system");
    });

    const PolyLevelSet p(Tensor::from_data({1.0}, {1, 1}), Tensor::from_data({0.0}, {1}), {{1}}, 1);
    check(test::raises([&] { (void)p.copies(-1); }, Error::wrong_value), "copies: negative a");

    ChecksScope off(false);
    check(p.copies(2).num_vars() == 2, "copies: valid with checks off");
    return test::finish("poly_level_set copies");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
