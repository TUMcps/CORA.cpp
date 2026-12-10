// test_polygon_vertices - Polygon::vertices: the corners of the pieces, each once

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/vertices_.m
// PROPERTY: contSet/@polygon/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "polygon_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Stated property: the vertices are the extreme corners of the pieces, each listed once, and
/// their hull is that of the polygon.
void corners_of_the_pieces() {
    Rng rng(13);
    const Polygon pgon = test::random_polygon(rng, 3);
    const std::vector<std::vector<double>> V = test::vertex_rows(pgon.vertices());
    std::size_t corners = 0;
    for (const Polytope &P : pgon.pieces()) {
        for (const std::vector<double> &x : test::vertex_rows(P.vertices())) {
            corners += std::count(V.begin(), V.end(), x) == 1 ? 1 : 0;
        }
    }
    std::vector<std::vector<double>> sorted = V;
    std::sort(sorted.begin(), sorted.end());
    check(corners >= V.size() && std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(),
          "vertices: every corner of a piece, each once");
    check(test::vertices_enclose(pgon, pgon.vertices(), rng),
          "vertices: the hull holds the polygon");
    check(test::unit_square().vertices().size(-2) == 4, "vertices: the four corners of the square");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    corners_of_the_pieces();
    check(Polygon::empty().vertices().shape() == Shape{0, 2},
          "vertices: the empty polygon has none");
    {
        ChecksScope off(false);
        check(test::unit_square().vertices().size(-2) == 4,
              "vertices: the same with the checks off");
    }
    return test::finish("polygon vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
