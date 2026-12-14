// test_polygon_vertices - Polygon::vertices: the outline of the union of the pieces

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/vertices_.m
// PROPERTY: contSet/@polygon/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/polygon/polygon.h"
#include "polygon_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The signed area of an outline of rows, positive counter-clockwise.
double aux_area(const std::vector<std::vector<double>> &p) {
    double sum = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        sum += p[i][0] * p[(i + 1) % p.size()][1] - p[(i + 1) % p.size()][0] * p[i][1];
    }
    return sum / 2;
}

/// Stated property: the vertices are the outline of the union of the pieces, counter-clockwise
/// and non-convex where the polygon is; Polygon(pgon.vertices()) is the polygon again.
void the_outline() {
    const Polygon L = test::l_shape();
    const std::vector<std::vector<double>> V = test::vertex_rows(L.vertices());
    bool right_turn = false;
    for (std::size_t i = 0; i < V.size(); ++i) {
        const std::vector<double> &p = V[i], &q = V[(i + 1) % V.size()], &r = V[(i + 2) % V.size()];
        right_turn =
            right_turn || (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]) < -1e-12;
    }
    check(V.size() == 6 && aux_area(V) > 0 && right_turn,
          "vertices: the six corners of the L, counter-clockwise, not convex");
    check(Polygon(L.vertices()).isequal(L), "vertices: Polygon(L.vertices()) is L");
    Rng rng(13);
    const Polygon pgon = test::random_polygon(rng, 3);
    check(test::vertices_enclose(pgon, pgon.vertices(), rng),
          "vertices: the hull holds the polygon");
    // the polygon of the outline: the same area and the same points (isequal is conservative)
    const Polygon again(pgon.vertices());
    const Tensor X = test::random_points(rng, 200, -3, 3);
    bool same = std::abs(again.volume() - pgon.volume()) <= 1e-9 * pgon.volume();
    for (int i = 0; i < 200; ++i) {
        same = same && again.contains(test::row(X, i)) == pgon.contains(test::row(X, i));
    }
    check(same, "vertices: Polygon(pgon.vertices()) is the region of pgon");
    check(test::unit_square().vertices().size(-2) == 4, "vertices: the four corners of the square");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    the_outline();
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
