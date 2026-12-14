// test_polytope_vertices - Polytope::vertices: the corners of a polytope in the plane and in space
//
// Property: the corners are the extreme points, counter-clockwise in the plane

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Matthias Althoff
// CORA: contSet/@polytope/vertices_.m
// PROPERTY: contSet/@polytope/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "polytope_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The signed area of the rows of a planar vertex tensor, positive counter-clockwise.
double aux_area(const Tensor &V) {
    const std::vector<std::vector<double>> p = test::vertex_rows(V);
    double area = 0.0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        area += p[i][0] * p[(i + 1) % p.size()][1] - p[(i + 1) % p.size()][0] * p[i][1];
    }
    return area / 2.0;
}

/// The square and the triangle: four and three corners, counter-clockwise.
void planes(const std::string &b) {
    const Tensor square = test::square_h().vertices();
    check(square.shape() == Shape{4, 2}, b + ": four corners");
    check(close(aux_area(square), 1.0), b + ": counter-clockwise, area 1");
    check(test::triangle_h().vertices().size(-2) == 3 && test::square_v().vertices().size(-2) == 4,
          b + ": the triangle and the vertex form");
    check(Polytope::empty(2).vertices().shape() == Shape{0, 2}, b + ": the empty set has none");
}

/// A cube has eight corners in space, a hypercube sixteen in four dimensions.
void solids(const std::string &b) {
    const Polytope cube(Interval(vec({0.0, 0.0, 0.0}), vec({1.0, 1.0, 1.0})));
    check(cube.vertices().shape() == Shape{8, 3}, b + ": the cube: eight corners");
    const Polytope cube4(Interval(vec({0.0, 0.0, 0.0, 0.0}), vec({1.0, 1.0, 1.0, 1.0})));
    check(cube4.vertices().shape() == Shape{16, 4}, b + ": the hypercube: sixteen corners");
}

/// The corners of random polygons lie in the set, and their shoelace area is its volume.
void properties(const std::string &b) {
    Rng rng(4);
    bool inside = true, same_area = true;
    for (int k = 0; k < 8; ++k) {
        const Polytope P = test::random_polytope(rng, 2, 5);
        const Tensor corners = P.vertices();
        for (const std::vector<double> &p : test::vertex_rows(corners)) {
            inside = inside && P.contains(vec(p), "exact", 1e-8);
        }
        same_area = same_area && close(aux_area(corners), P.volume(), 1e-8);
    }
    check(inside && same_area, b + ": corners in the set, area = volume");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        planes(b);
        solids(b);
        properties(b);
    });
    // an unbounded set has no vertex list; a batch of halfspaces needs a program per member
    check(test::raises([] { Polytope(Tensor({{1.0, 0.0}}), vec({1.0})).vertices(); },
                       Error::special_error),
          "vertices: an unbounded set");
    ChecksScope off(false);
    check(test::square_h().vertices().size(-2) == 4, "vertices: the same with the checks off");
    return test::finish("polytope vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
