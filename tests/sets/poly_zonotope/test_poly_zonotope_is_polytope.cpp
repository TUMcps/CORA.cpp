// test_poly_zonotope_is_polytope - PolyZonotope is_polytope: whether the set is a polytope
//
// Hand cases from CORA (checked with MATLAB R2024b, CORA v2026.1.0): the two examples of the
// documentation, a box, a square exponent; property: linear images of the factor box are polytopes.

// Authors:       Claude Sonnet 5.5
// Written:       18-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/isPolytope.m
// PROPERTY: contSet/@polyZonotope/isPolytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A set of two factors with the exponent rows E (one generator per row of G).
PolyZonotope aux_set(const std::vector<double> &G, const Exponents &E, const Tensor &c) {
    const auto h = int64_t(E.size());
    return {c, Tensor::from_data(G, {h, 2}), Tensor::zeros({0, 2}), E, {1, 2}};
}

/// The cases of CORA.
void hand_cases(const std::string &b) {
    const Tensor c = vec({-0.5, 0.0});
    check(aux_set({1.5, -0.5, -0.5, -2, -0.5, 0.5}, {{1, 0}, {0, 1}, {1, 1}}, c).is_polytope(),
          b + ": the first example is a polytope");
    check(!aux_set({-0.5, 0.5, -0.5, -2, 1.5, -0.5}, {{1, 0}, {0, 1}, {1, 1}}, c).is_polytope(),
          b + ": the second is not");
    const Tensor o = vec({0.0, 0.0});
    check(aux_set({1, 0, 0, 1}, {{1, 0}, {0, 1}}, o).is_polytope(), b + ": a box");
    check(aux_set({1, 0, 0, 1, 0.5, 0.5}, {{1, 0}, {0, 1}, {1, 1}}, o).is_polytope(),
          b + ": a box with the product");
    check(!aux_set({1, 0, 1, 1}, {{2, 0}, {1, 1}}, o).is_polytope(), b + ": a square exponent");
    check(aux_set({1, -1, 1, 1}, {{1, 0}, {0, 1}}, o).is_polytope(), b + ": a rotated box");
    check(aux_set({1, -1, 1, 1, 0.3, 0.2}, {{1, 0}, {0, 1}, {1, 1}}, o).is_polytope(),
          b + ": a small product term");
    check(!aux_set({1, -1, 1, 1, 2, -1}, {{1, 0}, {0, 1}, {1, 1}}, o).is_polytope(),
          b + ": a large product term");
}

/// Stated property: a set times s is a polytope exactly if the set is.
void every_scale(const std::string &b) {
    for (int e = -300; e <= 300; e += 25) {
        const double s = std::pow(10.0, e);
        const auto scaled = [&](std::vector<double> G) {
            for (double &g : G) {
                g *= s;
            }
            return aux_set(G, {{1, 0}, {0, 1}, {1, 1}}, vec({0.0, 0.0})).is_polytope();
        };
        check(scaled({1.5, -0.5, -0.5, -2, -0.5, 0.5}) && !scaled({1, -1, 1, 1, 2, -1}),
              b + ": the same answers at 1e" + std::to_string(e));
    }
}

/// A linear image of the factor box is a polytope, a parallelogram.
void property(const std::string &b) {
    Rng rng(4);
    for (int k = 0; k < 5; ++k) {
        const std::vector<double> G = rng.uniform(4, -2.0, 2.0);
        check(aux_set(G, {{1, 0}, {0, 1}}, vec({0.0, 0.0})).is_polytope(),
              b + ": a linear image of the box");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        hand_cases(b);
        property(b);
        every_scale(b);
    });
    {
        ChecksScope off(false);
        check(aux_set({1, 0, 0, 1}, {{1, 0}, {0, 1}}, vec({0.0, 0.0})).is_polytope(),
              "is_polytope: checks off");
    }
    return test::finish("poly_zonotope is_polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
