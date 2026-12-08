// test_con_zonotope_polytope - ConZonotope::polytope: the halfspace form of a constrained zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/polytope.m
// PROPERTY: contSet/@conZonotope/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_zonotope_testing.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed: the hexagon contains its corners and midpoints, not the points beyond a facet.
void polytope_known(const std::string &b) {
    const Polytope P = test::hexagon().polytope();
    check(P.contains(vec({1.0, 0.0})) && P.contains(vec({-1.0, 1.0})) &&
              P.contains(vec({0.5, -0.5})) && P.contains(vec({0.0, 0.0})),
          b + ": points of the hexagon");
    check(!P.contains(vec({1.0, 1.0})) && !P.contains(vec({-1.0, -1.0})) &&
              !P.contains(vec({1.1, 0.0})),
          b + ": points outside");
}

/// Stated property: the sampled points are in the polytope.
void polytope_property(const std::string &b) {
    Rng rng(76);
    const ConZonotope cz = test::random_con_zonotope(rng, 3, 5, 2);
    check(cz.polytope().contains(test::sample_points(cz, rng, 20).matrix_transpose()).all(),
          b + ": the points are inside");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        polytope_known(b);
        polytope_property(b);
    });
    const Tensor batched = Tensor::from_data({0.0, 0.0, 1.0, 1.0}, {2, 2});
    check(test::raises(
              [&] {
                  ConZonotope(batched,
                              Tensor::from_data({1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0}, {2, 2, 2})
                                  .matrix_transpose())
                      .polytope();
              },
              Error::not_supported),
          "polytope: a batch");
    ChecksScope off(false);
    check(test::hexagon().polytope().dim() == 2, "polytope: the same with the checks off");
    return test::finish("con_zonotope polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
