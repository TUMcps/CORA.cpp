// test_poly_zonotope_vertices - PolyZonotope vertices; Polygon and plot keep the shape

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/polygon.m
// PROPERTY: contSet/@polyZonotope/polygon.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::plotting;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points of an outline as numbers, row after row.
std::vector<double> aux_flat(const Outline &o) {
    std::vector<double> out;
    for (const Point &p : o) {
        out.insert(out.end(), p.begin(), p.end());
    }
    return out;
}

/// pZ = {(1, 0) + a (1, 1) + a b (0, 2) + (0, 1) t}: generators on a and a b, one independent.
PolyZonotope known() {
    return {vec({1.0, 0.0}),
            Tensor::from_data({1, 1, 0, 2}, {2, 2}),
            Tensor::from_data({0, 1}, {1, 2}),
            {{1, 0}, {1, 1}},
            {1, 2}};
}

/// The arc {(a, a^2) + [-0.05, 0.05]^2 : a in [-1, 1]}: a non-convex band along a parabola.
PolyZonotope arc() {
    return {vec({0.0, 0.0}),
            Tensor::from_data({1, 0, 0, 1}, {2, 2}),
            Tensor::from_data({0.05, 0, 0, 0.05}, {2, 2}),
            {{1}, {2}},
            {1}};
}

/// vertices() is a non-convex outline whose hull contains the set, and Polygon(pZ) and the plot
/// take it: the point (0, 0.8) is in the hull of the vertices but neither in the outline, the
/// polygon nor the plotted outline, and these are less than half the area of the hull.
void polygon_and_plot_keep_the_shape(const std::string &b) {
    const Tensor V = arc().vertices();
    const Polygon hull{Polytope(V)};
    const Polygon pgon(arc());
    check(hull.contains(vec({0.0, 0.8})) && !Polygon(V).contains(vec({0.0, 0.8})) &&
              !pgon.contains(vec({0.0, 0.8})),
          b + ": a point of the hull outside the outline and the polygon");
    const Polygon of_vertices(V);
    check(pgon.num_pieces() == of_vertices.num_pieces() && pgon.volume() == of_vertices.volume(),
          b + ": Polygon(pZ) is Polygon(pZ.vertices()): the same pieces and area");
    check(pgon.num_pieces() > 1 && pgon.volume() < 0.5 * hull.volume(),
          b + ": the polygon is the outline, not the hull");
    // the plot draws the outline as given: its area and whether it holds the point
    Figure fig;
    plot(fig, arc(), {0, 1});
    double drawn = 0;
    bool holds = false;
    for (const Figure::Layer &l : fig.layers()) {
        for (const Outline &o : l.polygons) {
            drawn += std::abs(area(o));
            holds = holds || Polygon(Tensor::from_data(aux_flat(o), {int64_t(o.size()), 2}))
                                 .contains(vec({0.0, 0.8}));
        }
    }
    check(drawn > 0 && drawn < 0.5 * hull.volume() && !holds,
          b + ": the plot draws the outline, not the hull");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(polygon_and_plot_keep_the_shape);
    test::for_each_backend([](const std::string &b) {
        Rng rng(5);
        // in the plane a polygon around the set, tighter than the zonotope's
        const Tensor V = known().vertices();
        check(V.ndim() == 2 && V.size(-1) == 2, b + ": vertices (p, 2)");
        check(test::vertices_enclose(known(), V, rng), b + ": the hull contains the set");
        const Tensor Z = known().zonotope().vertices();
        bool tighter = true;
        for (int k = 0; k < 20; ++k) {
            const std::vector<double> d = test::random_direction(rng, 2);
            tighter = tighter && test::vertex_support(V, d) <= test::vertex_support(Z, d) + 1e-9;
        }
        check(tighter, b + ": no wider than the zonotope");
        // the sample points of the set are inside the hull of the vertices
        const Tensor P = known().rand_point(50, rng);
        check(test::vertices_enclose(Polytope(P), V, rng), b + ": random points inside");
    });
    // a set without dependent factors is its zonotope: the hull of the vertices has its support
    {
        Rng rng(6);
        const Zonotope Zi(vec({1.0, -1.0}), Tensor({{1.0, 0.2}, {0.1, 0.8}, {-0.3, 0.4}}));
        const PolyZonotope independent(Zi.center(), Tensor::zeros({0, 2}), Zi.generators(), {}, {});
        const Tensor V = independent.vertices();
        bool same = true;
        for (int k = 0; k < 20; ++k) {
            const std::vector<double> d = test::random_direction(rng, 2);
            same = same && std::abs(test::vertex_support(V, d) - test::support(Zi, d)) < 1e-9;
        }
        check(same, "vertices: without dependent factors, those of the zonotope");
    }
    // beyond the plane the zonotope's vertices
    const PolyZonotope S3(vec({0.0, 0.0, 0.0}), Tensor::eye(3), Tensor::zeros({0, 3}),
                          {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {1, 2, 3});
    check(test::close(S3.vertices(), S3.zonotope().vertices(), 0),
          "vertices: the zonotope's in 3D");
    check(test::raises([] { PolyZonotope::empty(0).vertices(); }, Error::not_supported),
          "vertices: dimension zero");
    ChecksScope off(false);
    check(known().vertices().size(-2) > 0, "vertices: valid with the checks off");
    return test::finish("poly_zonotope vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
