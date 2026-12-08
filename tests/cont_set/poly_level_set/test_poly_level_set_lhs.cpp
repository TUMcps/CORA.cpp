// test_poly_level_set_lhs - PolyLevelSet lhs: verbatim PolyZonotope A mu_R(x) - b

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: unit test for PolyLevelSet::lhs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        // duplicate exponent (1, 0) and zero column (2, 1) must stay unmerged and undropped
        const Tensor a = Tensor::from_data({1.5, -2.0, 0.0, //
                                            0.0, 3.0, 0.0},
                                           {2, 3});
        const Tensor rhs = Tensor::from_data({0.0, -4.0}, {2});
        const Exponents r = {{1, 0}, {1, 0}, {2, 1}};
        const PolyLevelSet p(a, rhs, r, 2);
        const PolyZonotope z = p.lhs({10, 20});
        check(z.dim() == 2 && z.num_dependent() == 3 &&
                  z.independent_generators().shape() == Shape({0, 2}),
              b + ": dimension, dependent and independent generator counts");
        check(z.ids() == std::vector<int64_t>({10, 20}) && z.exponents() == r,
              b + ": identifiers and exponents preserved verbatim");
        // center is -b with +0.0 sign preserved for zero rows
        check(close(z.center(), {0.0, 4.0}, 0) && !std::signbit(z.center().data()[0]),
              b + ": center is -b and zero row stays +0");
        check(close(z.generators(),
                    {1.5, 0.0,  //
                     -2.0, 3.0, //
                     0.0, 0.0},
                    0),
              b + ": generators equal A transposed");
        // compact_gens merges the two columns of equal exponents; the zero column stays
        check(z.compact_gens().num_dependent() == 2, b + ": compact_gens merges duplicates");
        // empty system yields a 0-dim PolyZonotope with the given factor ids
        const PolyZonotope empty_z = PolyLevelSet::none(rhs, 2).lhs({3, 7});
        check(empty_z.dim() == 0 && empty_z.num_dependent() == 0 &&
                  empty_z.ids() == std::vector<int64_t>({3, 7}),
              b + ": empty system lhs");
    });

    const PolyLevelSet p(Tensor::from_data({1.0}, {1, 1}), Tensor::from_data({2.0}, {1}), {{1}}, 1);
    check(test::raises([&] { (void)p.lhs({5, 6}); }, Error::wrong_value), "lhs: too many ids");
    check(test::raises([&] { (void)p.lhs({}); }, Error::wrong_value), "lhs: too few ids");

    // two factors with the same id
    const PolyLevelSet two(Tensor::from_data({1.0, 1.0}, {1, 2}), Tensor::from_data({0.0}, {1}),
                           {{1, 0}, {0, 1}}, 2);
    check(test::raises([&] { (void)two.lhs({4, 4}); }, Error::wrong_value), "lhs: duplicate ids");
    check(two.lhs({4, 5}).ids() == std::vector<int64_t>({4, 5}), "lhs: distinct ids pass");

    ChecksScope off(false);
    check(close(p.lhs({5}).center(), {-2.0}, 0), "lhs: valid with checks off");
    return test::finish("poly_level_set lhs");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
