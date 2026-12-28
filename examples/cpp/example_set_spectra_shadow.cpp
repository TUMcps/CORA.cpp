// example_set_spectra_shadow - spectrahedral shadows and what is computed with them
//
// The solutions of a linear matrix inequality: an ellipse cut by a polytope, the hull with a
// segment and an image of it are again such sets, and exact. Whether a point is in the set and
// how far it reaches are semidefinite programs.
//
// Syntax:
//           build/examples/cpp/example_set_spectra_shadow
//
// Outputs:
//           the sizes of the sets, whether two points are in the set, its box
//
// See also: example_linear_prob_01, the Python example of the same name

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: examples/contSet/example_spectraShadow.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zonotope/zonotope.h"

#include <iostream>

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    // Sets ------------------------------------------------------------------------------------

    const Ellipsoid E(Tensor({0.0, 0.0}), Tensor({{4.0, 1.0}, {1.0, 1.0}}));
    const Polytope P(Tensor({{1.0, 1.0}}), Tensor({1.0}));
    const Zonotope segment(Tensor({3.0, 2.0}), Tensor({{0.5, 0.0}}));


    // Operations ------------------------------------------------------------------------------

    // the ellipse cut by the halfspace x1 + x2 <= 1, both converted
    const SpectraShadow cut = SpectraShadow(E).intersect(SpectraShadow(P));
    std::cout << "the cut: " << cut.num_generators() << " variables, matrices of size "
              << cut.A().size(1) << "\n";
    std::cout << "(-1, 0) is in it: " << cut.contains(Tensor({-1.0, 0.0})).all() << "\n";
    std::cout << "(1.5, 0.5) is in it: " << cut.contains(Tensor({1.5, 0.5})).all() << "\n";
    // the bounds are programs over the variables
    const Interval box = cut.interval();
    std::cout << "its box: " << box.inf() << " to " << box.sup() << "\n";
    std::cout << "a zonotope around it: " << cut.zonotope().nr_generators() << " generators\n";
    // the hull with a segment, and its image on a line
    const SpectraShadow hull = cut.convex_hull(SpectraShadow(segment));
    const SpectraShadow image = hull.linear_map(Tensor({{1.0, -1.0}}));
    std::cout << "the image of the hull: dimension " << image.dim() << ", "
              << image.num_generators() << " variables\n";

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
