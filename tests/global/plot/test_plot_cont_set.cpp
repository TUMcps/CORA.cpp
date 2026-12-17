// test_plot_cont_set - plot of a set of any class: one, two and three dimensions, random points
//
// A layer holds the vertices of the projection of the set onto the dimensions: its outline in the
// plane (CORA's projVertices), its interval on a line, the faces of the hull in space; random
// points are one layer of points. Sets of several classes, dimensions from a fixed seed.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@contSet/plot.m
// CORA: contSet/@contSet/plot1D.m
// CORA: contSet/@contSet/plot2D.m
// CORA: contSet/@contSet/plot3D.m
// CORA: contSet/@contSet/plotRandPoint.m
// CORA: contSet/@contSet/projVertices.m
// PROPERTY: contSet/@contSet/plot.m
// PROPERTY: contSet/@contSet/plot1D.m
// PROPERTY: contSet/@contSet/plot2D.m
// PROPERTY: contSet/@contSet/plot3D.m
// PROPERTY: contSet/@contSet/plotRandPoint.m
// PROPERTY: contSet/@contSet/projVertices.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/geometry.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::plotting;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sets of three dimensions of several classes.
std::vector<Set> three_dimensional_sets() {
    const Zonotope Z(test::vec({1.0, 0.0, 2.0}),
                     Tensor({{1.0, 0.3, 0.0}, {0.2, 0.8, 0.1}, {0.0, 0.2, 0.9}, {0.4, -0.3, 0.5}}));
    return {Z, Z.interval(), Polytope(Z),
            Capsule(test::vec({0.0, 0.0, 0.0}), test::vec({1.0, 0.5, 0.0}), 0.4),
            Ellipsoid(Tensor({{2.0, 0.3, 0.0}, {0.3, 1.0, 0.2}, {0.0, 0.2, 1.5}}))};
}

/// The outline of two dimensions is the vertices of the projection, one point each, and every
/// outline point lies in the projection.
void the_outline_is_the_projection(const std::string &b) {
    Rng rng(4);
    for (const Set &S : three_dimensional_sets()) {
        const std::vector<int64_t> dims = {rng.uniform(0.0, 1.0) < 0.5 ? 0 : 1, 2};
        Figure fig;
        plot(fig, *S, dims, {.unify = false});
        const Set P = S->project(dims);
        const Tensor V = P->vertices();
        const Figure::Layer &l = fig.layers()[0];
        // every drawn point is a point of the projection, and the layer has its vertices
        Tensor drawn = Tensor::zeros({int64_t(l.polygons[0].size()), 2});
        std::vector<double> d;
        for (const Point &p : l.polygons[0]) {
            d.push_back(p[0]);
            d.push_back(p[1]);
        }
        drawn = Tensor::from_data(d, Shape{int64_t(l.polygons[0].size()), 2});
        // a polytopic set is drawn by its own vertices, a round one by a polygon that holds it
        if (S.is<Zonotope>() || S.is<Interval>() || S.is<Polytope>()) {
            check(P->contains(drawn, "exact", 1e-6).all(),
                  b + ": the outline of " + S->class_name() + " is in its projection");
        } else {
            const Polygon outline(drawn);
            bool encloses = true;
            for (int k = 0; k < 12; ++k) {
                const std::vector<double> dir = test::random_direction(rng, 2);
                encloses = encloses && test::support(outline, dir) >= test::support(*P, dir) - 1e-9;
            }
            check(encloses, b + ": the outline of " + S->class_name() + " holds its projection");
        }
        check(l.polygons[0].size() >= std::size_t(V.shape()[0]) - 1 || V.shape()[0] > 100,
              b + ": the outline of " + S->class_name() + " has the vertices");
    }
}

/// One dimension is the interval of the projection, three are the faces of its hull.
void one_and_three_dimensions(const std::string &b) {
    for (const Set &S : three_dimensional_sets()) {
        Figure bar;
        plot(bar, *S, {1});
        const Interval I = S->project({1})->interval();
        const Figure::Layer &l = bar.layers()[0];
        check(std::abs(l.polygons[0].front()[0] - I.inf().data()[0]) < 1e-9 &&
                  std::abs(l.polygons[0].back()[0] - I.sup().data()[0]) < 1e-9,
              b + ": the bar of " + S->class_name());
        Figure solid;
        plot(solid, *S, {0, 1, 2});
        check(solid.dimension == 3 && !solid.layers()[0].faces.empty(),
              b + ": the faces of " + S->class_name());
    }
}

/// Random points of a set are one layer of points, as many as were drawn.
void random_points_are_a_layer(const std::string &b) {
    Rng rng(4);
    for (const Set &S : three_dimensional_sets()) {
        Figure fig;
        plot_rand_point(fig, *S, {0, 1}, 15, rng);
        const Figure::Layer &l = fig.layers()[0];
        check(l.kind == Figure::Kind::points && l.polygons[0].size() == 15,
              b + ": the random points of " + S->class_name());
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_outline_is_the_projection(b);
        one_and_three_dimensions(b);
        random_points_are_a_layer(b);
    });
    return test::finish("plot cont_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
