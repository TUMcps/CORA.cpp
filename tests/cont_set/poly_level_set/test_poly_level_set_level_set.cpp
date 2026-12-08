// test_poly_level_set_level_set - PolyLevelSet level_set: polynomial rows as equality LevelSet

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: unit test for PolyLevelSet::level_set

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/level_set/level_set.h"
#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        // row 0: 2 x_0^2 + x_1 - 1 = 0; row 1: -x_0 x_1 + 0.5 = 0
        const PolyLevelSet p(Tensor::from_data({2.0, 1.0, 0.0, 0.0, 0.0, -1.0}, {2, 3}),
                             Tensor::from_data({1.0, -0.5}, {2}), {{2, 0}, {0, 1}, {1, 1}}, 2);
        const LevelSet ls = p.level_set();
        check(ls.dim() == 2 && ls.num_equations() == 2, b + ": dimension and equation count");
        check(ls.comp_ops() == std::vector<CompOp>({CompOp::eq, CompOp::eq}),
              b + ": all rows use equality comparison");
        // evaluate fun_han at (0, 0), (1, -1), (0.5, 0.5), (1, 0.5)
        const Tensor pts = Tensor::from_data({0.0, 0.0, 1.0, -1.0, 0.5, 0.5, 1.0, 0.5}, {4, 2});
        check(close(ls.fun_han(pts),
                    {-1.0, 0.5, //
                     0.0, 1.5,  //
                     0.0, 0.25, //
                     1.5, 0.0},
                    0),
              b + ": fun_han matches A mu_R(x) - b");
        // x_0^2 - x_1 = 0 and x_0 = 0.5 -> (0.5, 0.25) is the root
        const PolyLevelSet roots(Tensor::from_data({1.0, -1.0, 0.0, 0.0, 0.0, 1.0}, {2, 3}),
                                 Tensor::from_data({0.0, 0.5}, {2}), {{2, 0}, {0, 1}, {1, 0}}, 2);
        const LevelSet ls_roots = roots.level_set();
        check(ls_roots.contains(Tensor::from_data({0.5, 0.25}, {1, 2})),
              b + ": level_set contains exact root");
        // unconstrained LevelSet accepts roots outside [-1, 1]^p when equation holds
        const PolyLevelSet line(Tensor::from_data({1.0}, {1, 1}), Tensor::from_data({2.0}, {1}),
                                {{1}}, 1);
        check(line.level_set().contains(Tensor::from_data({2.0}, {1, 1})),
              b + ": level_set omits the [-1, 1]^p box constraint");
        check(!line.contains(Tensor::from_data({2.0}, {1, 1})),
              b + ": PolyLevelSet::contains still enforces [-1, 1]^p");
    });

    // no error case: the constructor validated A, b and R

    ChecksScope off(false);
    const PolyLevelSet p(Tensor::from_data({1.0}, {1, 1}), Tensor::from_data({0.0}, {1}), {{1}}, 1);
    check(p.level_set().num_equations() == 1, "level_set: valid with checks off");
    return test::finish("poly_level_set level_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
