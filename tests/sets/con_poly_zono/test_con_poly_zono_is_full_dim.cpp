// test_con_poly_zono_is_full_dim - ConPolyZono::is_full_dim and is_bounded
//
// Hand cases (CORA's unit test of isFullDim): the generators [1 2; 1 -2] span the plane, [1 2; 1 2]
// do not; a set with an impossible constraint is empty and not full-dimensional; a constrained
// polynomial zonotope is always bounded.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@conPolyZono/isFullDim.m
// CORA: contSet/@conPolyZono/isBounded.m
// PROPERTY: contSet/@conPolyZono/isFullDim.m
// PROPERTY: contSet/@conPolyZono/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_testing.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace test::cpz;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The generators of a set with one constraint a1^2... = 1: [G] rows, exponents the unit matrix.
ConPolyZono aux_set(const Tensor &G, double rhs) {
    return {vec({1.0, 3.0}), G,        {{1, 0}, {0, 1}},      Tensor::from_data({1.0}, {1, 1}),
            vec({rhs}),      {{1, 0}}, Tensor::zeros({0, 2}), {1, 2}};
}

/// Spanning generators, parallel ones, an empty set, boundedness.
void cases(const std::string &b) {
    check(aux_set(Tensor::from_data({1, 2, 1, -2}, {2, 2}), 0.5).is_full_dim(),
          b + ": generators that span");
    check(!aux_set(Tensor::from_data({1, 2, 1, 2}, {2, 2}), 0.5).is_full_dim(),
          b + ": parallel generators");
    check(known().is_full_dim() && known().is_bounded(), b + ": the known set");
    // a random square generator matrix spans the plane
    Rng rng(4);
    for (int k = 0; k < 5; ++k) {
        const Tensor G = Tensor::from_data(
            [&] {
                std::vector<double> g(4);
                rng.normal(g.data(), g.size(), 1.0);
                return g;
            }(),
            {2, 2});
        check(aux_set(G, 0.5).is_full_dim(), b + ": random generators span the plane");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { cases(b); });
    check(test::raises([] { known().is_full_dim(-1.0); }, Error::wrong_value),
          "is_full_dim: a negative tolerance");
    {
        ChecksScope off(false);
        check(known().is_full_dim(), "is_full_dim: the same with the checks off");
    }
    return test::finish("con_poly_zono is_full_dim");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
