// test_poly_zonotope_is_polytope - PolyZonotope is_polytope: whether the set is a polytope
//
// True where proven (a zonotope, one dimension), false elsewhere, also on CORALean's non-convex
// set that CORA's corner test accepts.

// Authors:       Claude Sonnet 5.5
// Written:       18-December-2026
// Last update:   23-December-2026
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

/// True where proven: monomials without a common factor (a zonotope), one dimension.
void proven(const std::string &b) {
    const Tensor o = vec({0.0, 0.0});
    check(aux_set({1, 0, 0, 1}, {{1, 0}, {0, 1}}, o).is_polytope(), b + ": a box");
    check(aux_set({1, -1, 1, 1}, {{1, 0}, {0, 1}}, o).is_polytope(), b + ": a rotated box");
    // CORA answers false for every exponent above 1
    check(aux_set({1, 0, 0, 1}, {{2, 0}, {0, 3}}, o).is_polytope(), b + ": curved exponents");
    check(PolyZonotope(vec({0.0}), Tensor({{1.0}, {1.0}}), Tensor::zeros({0, 1}), {{2}, {1}}, {1})
              .is_polytope(),
          b + ": one dimension");
    Rng rng(4);
    for (int k = 0; k < 5; ++k) {
        const std::vector<double> G = rng.uniform(4, -2.0, 2.0);
        check(aux_set(G, {{1, 0}, {0, 1}}, o).is_polytope(), b + ": a linear image of the box");
    }
}

/// False elsewhere: CORALean PolyZonotope.isPolytopeCex_coraAccepts is a non-convex set that
/// CORA's corner test accepts.
void not_proven(const std::string &b) {
    const PolyZonotope cex(vec({0.0, 0.0}), Tensor({{2.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}}),
                           Tensor::zeros({0, 2}), {{1, 0, 0}, {0, 1, 0}, {1, 0, 1}}, {1, 2, 3});
    check(!cex.is_polytope(), b + ": CORALean's non-convex set");
    const Tensor o = vec({0.0, 0.0});
    check(!aux_set({1, 0, 1, 1}, {{2, 0}, {1, 1}}, o).is_polytope(), b + ": a shared factor");
    // CORA's example of a polytope, not proven by this test
    check(!aux_set({1.5, -0.5, -0.5, -2, -0.5, 0.5}, {{1, 0}, {0, 1}, {1, 1}}, vec({-0.5, 0.0}))
               .is_polytope(),
          b + ": a product term");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        proven(b);
        not_proven(b);
    });
    {
        ChecksScope off(false);
        check(aux_set({1, 0, 0, 1}, {{1, 0}, {0, 1}}, vec({0.0, 0.0})).is_polytope(),
              "is_polytope: checks off");
    }
    return test::finish("poly_zonotope is_polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
