// test_plot_splits - sets as the zonotopes of their pieces

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/plot3D.m
// CORA: contSet/@conPolyZono/plot3D.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::plotting;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A box in space, as a polynomial zonotope.
PolyZonotope box() { return PolyZonotope(Zonotope(vec({0.0, 0.0, 0.0}), Tensor::eye(3))); }

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Figure fig;
    plot_splits(fig, box(), 2, {0, 1, 2});
    check(fig.dimension == 3 && fig.layers().size() == 1 && !fig.layers()[0].faces.empty(),
          "one surface");
    Figure whole;
    plot(whole, box(), {0, 1, 2});
    check(whole.layers().size() == 1 && whole.layers()[0].faces.size() == 6, "the common plot");
    // constrained polynomial zonotopes
    Figure constrained;
    plot_splits(constrained, ConPolyZono(box()), 1, {0, 1, 2});
    check(constrained.layers().size() == 1 && !constrained.layers()[0].faces.empty(),
          "a constrained polynomial zonotope");
    Figure common;
    plot(common, ConPolyZono(box()), {0, 1, 2});
    check(common.layers().size() == 1, "and by the common plot");
    // one constraint on two factors: A (1, 2), one row, the pieces on a1 = a2
    Figure diagonal;
    plot_splits(diagonal,
                ConPolyZono(vec({0.0, 0.0}), Tensor::eye(2), Exponents{{1, 0}, {0, 1}},
                            Tensor({{1.0, -1.0}}), vec({0.0}), Exponents{{1, 0}, {0, 1}},
                            Tensor::zeros({0, 2}), {1, 2}),
                2);
    check(diagonal.layers().size() == 1 && !diagonal.layers()[0].polygons.empty(),
          "a constraint of more monomials than equations");
    Figure plane;
    plot_splits(plane, ConZonotope(Zonotope(vec({0.0, 0.0}), Tensor::eye(2))), 1);
    check(plane.layers().size() == 1 && !plane.layers()[0].polygons.empty(),
          "a constrained zonotope");
    check(test::raises([&] { plot_splits(fig, box(), -1, {0, 1, 2}); }, Error::wrong_value),
          "negative splits");
    ChecksScope off(false);
    plot_splits(plane, box(), 0);
    check(plane.layers().size() == 2, "with the checks off");
    return test::finish("plot splits");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
