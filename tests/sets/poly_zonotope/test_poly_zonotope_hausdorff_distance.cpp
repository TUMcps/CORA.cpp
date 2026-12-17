// test_poly_zonotope_hausdorff_distance - PolyZonotope::hausdorff_distance to a point cloud
//
// Hand case: the box [-1, 1]^2 against its center is sqrt(2) away at the corners, against its
// corners 0 (the vertices of the enclosure are the corners);
// the stated property on a random set: the cloud of the vertices of the zonotope enclosure is at
// distance 0 before any split.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/hausdorffDist.m
// PROPERTY: contSet/@polyZonotope/hausdorffDist.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "testing.h"

#include <cmath>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The box against its center, and against its four corners.
void hand_cases(const std::string &b) {
    const PolyZonotope box(vec({0.0, 0.0}), Tensor::from_data({1, 0, 0, 1}, {2, 2}),
                           Tensor::zeros({0, 2}), {{1, 0}, {0, 1}}, {1, 2});
    check(close(box.hausdorff_distance(Tensor::from_data({0, 0}, {1, 2}), 0), std::sqrt(2.0)),
          b + ": a corner is sqrt 2 from the center");
    const Tensor corners = Tensor::from_data({1, 1, 1, -1, -1, 1, -1, -1}, {4, 2});
    check(close(box.hausdorff_distance(corners, 0), 0.0), b + ": the corners are vertices");
}

/// The cloud of the vertices of the zonotope enclosure is at distance 0 before any split, and the
/// distance is finite and not negative after some.
void enclosure_vertices(const std::string &b) {
    Rng rng(12);
    const PolyZonotope P = PolyZonotope::generate_random(rng, 2, std::nullopt, 3, 2);
    const Tensor cloud = P.zonotope().vertices();
    check(close(P.hausdorff_distance(cloud, 0), 0.0), b + ": the vertices of the enclosure");
    const double d = P.hausdorff_distance(cloud, 3);
    check(d >= 0.0 && std::isfinite(d), b + ": after splits");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        hand_cases(b);
        enclosure_vertices(b);
    });
    check(test::raises([] { PolyZonotope::origin(2).hausdorff_distance(Tensor::zeros({1, 3})); },
                       Error::dimension_mismatch),
          "hausdorff_distance: the points need two coordinates");
    check(
        test::raises([] { PolyZonotope::origin(2).hausdorff_distance(Tensor::zeros({1, 2}), -1); },
                     Error::wrong_value),
        "hausdorff_distance: negative splits");
    {
        ChecksScope off(false);
        check(close(PolyZonotope::origin(2).hausdorff_distance(Tensor::zeros({1, 2}), 1), 0.0),
              "hausdorff_distance: the same with the checks off");
    }
    return test::finish("poly_zonotope hausdorff_distance");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
