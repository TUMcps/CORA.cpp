// example_set_spectra_shadow - spectrahedral shadows and what is computed with them
//
// The solutions of a linear matrix inequality: an ellipse cut by a polytope, the hull with a
// segment and an image of it are again such sets, and exact. A solution shows that a point is in
// the set.
//
// Syntax:
//           build/examples/cpp/example_set_spectra_shadow
//
// Outputs:
//           the sizes of the sets and whether two points solve the inequality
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
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstddef>
#include <iostream>

using namespace cora;
using namespace cora::sets;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether x, as a point of both sets of the intersection, solves its inequality.
bool aux_solves(const SpectraShadow &S, const Tensor &x) {
    Tensor M = S.A().slice(0, 0, 1).squeeze(0);
    // the variables of the ellipse, those of the polytope and the common point are x
    for (int j = 0; j < 6; ++j) {
        M = M + S.A().slice(0, j + 1, j + 2).squeeze(0) * x.data()[std::size_t(j % 2)];
    }
    return M.eigh().first.min().item() >= -1e-9;
}

} // namespace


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
    std::cout << "(-1, 0) is in it: " << aux_solves(cut, Tensor({-1.0, 0.0})) << "\n";
    std::cout << "(1.5, 0.5) is in it: " << aux_solves(cut, Tensor({1.5, 0.5})) << "\n";
    // the hull with a segment, and its image on a line
    const SpectraShadow hull = cut.convex_hull(SpectraShadow(segment));
    const SpectraShadow image = hull.linear_map(Tensor({{1.0, -1.0}}));
    std::cout << "the image of the hull: dimension " << image.dim() << ", "
              << image.num_generators() << " variables\n";

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
