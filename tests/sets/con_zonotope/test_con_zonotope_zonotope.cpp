// test_con_zonotope_zonotope - ConZonotope::zonotope: a zonotope around a set

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/zonotope.m
// PROPERTY: contSet/@conZonotope/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_zonotope_testing.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Without constraints the zonotope itself; the hexagon is inside its zonotope by both methods.
void zonotope_known(const std::string &b) {
    const ConZonotope plain(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 2.0}}));
    check(close(plain.zonotope().center().expand_dims(-1), {1, 2}, 0) &&
              close(plain.zonotope().generators().matrix_transpose(), {1, 0, 0, 2}, 0),
          b + ": without constraints");
    // a point: the constraints fix both factors
    const ConZonotope point(vec({1.0, 1.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}),
                            Tensor({{1.0, 0.0}, {0.0, 1.0}}), vec({0.5, 0.25}));
    check(close(point.zonotope().center().expand_dims(-1), {1.5, 1.25}, 1e-9) &&
              point.zonotope().nr_generators() <= 2,
          b + ": a point");
}

/// Stated property: the zonotope contains the vertices and the sampled points, for both methods.
void zonotope_property(const std::string &b) {
    Rng rng(77);
    for (int k = 0; k < 3; ++k) {
        const ConZonotope cz = test::random_con_zonotope(rng, 3, 5, 2);
        const Tensor points = test::sample_points(cz, rng, 20);
        check(cz.zonotope().contains(points.matrix_transpose()).all(),
              b + ": nullSpace contains the points");
        check(cz.zonotope("reduce").contains(points.matrix_transpose()).all(),
              b + ": reduce contains the points");
    }
    const Tensor corners = Tensor::from_data({1, 0, 1, -1, 0, -1, -1, 0, -1, 1, 0, 1}, {6, 2});
    // the zonotope is rounded: a corner on its boundary is held within a tolerance
    check(test::hexagon().zonotope().contains(corners, "exact", default_tol(DType::float64)).all(),
          b + ": the corners of the hexagon");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        zonotope_known(b);
        zonotope_property(b);
    });
    check(test::raises([] { ConZonotope::empty(2).zonotope(); }, Error::empty_set),
          "zonotope: the empty set");
    check(test::raises([] { test::hexagon().zonotope("pca"); }, Error::wrong_value),
          "zonotope: a method");
    ChecksScope off(false);
    check(test::hexagon().zonotope().dim() == 2, "zonotope: the same with the checks off");
    return test::finish("con_zonotope zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
