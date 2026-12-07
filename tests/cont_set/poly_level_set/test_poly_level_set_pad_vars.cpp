// test_poly_level_set_pad_vars - PolyLevelSet pad_vars: append unused factors

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: unit test for PolyLevelSet::pad_vars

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
        // x_0 - 2 x_1^2 = 0.5 over 2 factors
        const PolyLevelSet p(Tensor::from_data({1.0, -2.0}, {1, 2}), Tensor::from_data({0.5}, {1}),
                             {{1, 0}, {0, 2}}, 2);
        const PolyLevelSet q = p.pad_vars(3);
        check(q.num_rows() == 1 && q.num_monomials() == 2 && q.num_vars() == 5,
              b + ": factor count increases by r");
        check(close(q.A(), {1.0, -2.0}, 0) && close(q.b(), {0.5}, 0),
              b + ": coefficients and rhs unchanged");
        check(q.exponents() == Exponents({{1, 0, 0, 0, 0}, {0, 2, 0, 0, 0}}),
              b + ": exponent columns padded with trailing zeros");
        // padded factors must lie in [-1, 1] but do not affect the equations
        check(q.contains(Tensor::from_data({1.0, 0.5, 0.9, -0.8, 0.0}, {1, 5})),
              b + ": arbitrary padded factors in [-1, 1] accepted");
        check(!q.contains(Tensor::from_data({1.0, 0.5, 1.5, 0.0, 0.0}, {1, 5})),
              b + ": padded factor outside [-1, 1] rejected");
        check(!q.contains(Tensor::from_data({0.0, 0.5, 0.0, 0.0, 0.0}, {1, 5})),
              b + ": equation violation still rejected");
        // padding by zero leaves the system unchanged
        const PolyLevelSet q0 = p.pad_vars(0);
        check(q0.num_vars() == 2 && q0.exponents() == p.exponents(), b + ": pad_vars(0) identity");
        // padding an empty system increases factor count without adding rows
        const PolyLevelSet empty_p = PolyLevelSet::none(p.b(), 2).pad_vars(2);
        check(empty_p.num_rows() == 0 && empty_p.num_monomials() == 0 && empty_p.num_vars() == 4,
              b + ": empty system padded");
    });

    const PolyLevelSet p(Tensor::from_data({1.0}, {1, 1}), Tensor::from_data({0.0}, {1}), {{1}}, 1);
    check(test::raises([&] { (void)p.pad_vars(-1); }, Error::wrong_value), "pad_vars: negative r");

    ChecksScope off(false);
    check(p.pad_vars(2).num_vars() == 3, "pad_vars: valid with checks off");
    return test::finish("poly_level_set pad_vars");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
