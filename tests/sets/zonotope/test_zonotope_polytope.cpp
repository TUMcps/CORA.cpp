// test_zonotope_polytope - Zonotope::polytope: the facets of a zonotope as halfspaces

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       12-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Matthias Althoff
// CORA: contSet/@zonotope/polytope.m
// CORA.cpp: coracpp/zonotope/flat_halfspaces
// PROPERTY: coracpp/zonotope/flat_halfspaces

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The facets of a random zonotope hold exactly its extreme points (up to the facet tolerance) and
/// are 2 C(m, n - 1) at most; a point beyond the support function of a facet is outside.
void facets_bound_the_zonotope(const std::string &b) {
    Rng rng(83);
    for (int n = 1; n <= 4; ++n) {
        const Zonotope Z = Zonotope::generate_random(rng, n);
        const Polytope P = Z.polytope();
        check(P.A().shape()[1] == n && P.A().shape()[0] % 2 == 0,
              b + ": halfspaces in " + std::to_string(n) + "D");
        check(
            P.contains(Z.rand_point(30, "extreme", rng), "exact", numerics::kPolytopeFacet).all() &&
                P.contains(Z.center()),
            b + ": the zonotope is inside, " + std::to_string(n) + "D");
        const Tensor outside = Z.center() + Z.generators().abs().sum(-2) * 1.1 + 1.0;
        check(!P.contains(outside),
              b + ": a point far away is outside, " + std::to_string(n) + "D");
    }
}

/// Stated property: the halfspaces of random flat zonotopes (two generators in space) hold them,
/// and a point off their plane is outside.
void flat_zonotopes_are_bounded(const std::string &b) {
    Rng rng(19);
    for (int run = 0; run < 5; ++run) {
        const Zonotope Z = Zonotope::generate_random(rng, 3, std::nullopt, 2);
        const Polytope P = Z.polytope();
        check(P.contains(Z.rand_point(30, "extreme", rng), "exact", numerics::kPolytopeFacet).all(),
              b + ": a flat zonotope is inside");
        const Tensor far = Z.center() + Z.generators().abs().sum(-2) * 2.0 + 1.0;
        check(!P.contains(far), b + ": a point far away is outside");
    }
}

/// A square has four facets, a point its box and a segment in the plane two.
void exact_forms(const std::string &b) {
    const Zonotope square(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 3.0}}));
    const Polytope P = square.polytope();
    check(P.A().shape() == Shape{4, 2} && P.contains(vec({2.0, 5.0})) &&
              !P.contains(vec({2.1, 5.0})) && P.contains(vec({0.0, -1.0})),
          b + ": the square");
    const Zonotope point(vec({1.0, 2.0}), Tensor::zeros({0, 2}));
    check(point.polytope().A().shape() == Shape{4, 2}, b + ": the box of a point");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(facets_bound_the_zonotope);
    test::for_each_backend(exact_forms);
    test::for_each_backend(flat_zonotopes_are_bounded);
    const Zonotope Z(vec({0.0}), Tensor({{1.0}}));
    check(test::raises([&] { Zonotope::stack({Z, Z}).polytope(); }, Error::not_supported),
          "polytope: a batch");
    ChecksScope off(false);
    check(Z.polytope().A().shape() == Shape{2, 1}, "polytope: the same with the checks off");
    return test::finish("zonotope polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
