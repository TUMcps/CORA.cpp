// test_polytope_vertices_special - Polytope::vertices and the halfspaces of degenerate point sets
//
// Property: the vertices of the halfspaces of a point set are the extreme points of the set

// Authors:       Claude Sonnet 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Matthias Althoff
// CORA: contSet/@polytope/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <algorithm>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the rows of V (as a set) are the rows of the expected points, in any order.
bool aux_same_points(const Tensor &V, const std::vector<std::vector<double>> &expected) {
    const std::vector<std::vector<double>> rows = test::vertex_rows(V);
    if (rows.size() != expected.size()) {
        return false;
    }
    return std::all_of(expected.begin(), expected.end(), [&](const std::vector<double> &e) {
        return std::any_of(rows.begin(), rows.end(), [&](const std::vector<double> &r) {
            return r.size() == e.size() &&
                   std::equal(r.begin(), r.end(), e.begin(),
                              [](double a, double b) { return test::close(a, b, 1e-9); });
        });
    });
}

/// The halfspaces of a point set whose hull is a point, a segment or a lower-dimensional piece:
/// compacted, they hold the points and the points between them, and nothing outside.
void hulls_of_degenerate_point_sets() {
    // one point in the plane (twice)
    const Polytope point(Tensor({{1.0, 2.0}, {1.0, 2.0}}));
    const Polytope point_h = point.compact("all");
    check(point_h.contains(vec({1.0, 2.0})) && !point_h.contains(vec({1.0, 2.1})) &&
              !point_h.contains(vec({0.9, 2.0})),
          "hull of one point: that point");
    check(aux_same_points(point_h.vertices(), {{1.0, 2.0}}), "hull of one point: one vertex");
    // a vertical and an oblique segment
    const Polytope vertical(Tensor({{0.0, 0.0}, {0.0, 2.0}, {0.0, 1.0}}));
    const Polytope vertical_h = vertical.compact("all");
    check(vertical_h.contains(vec({0.0, 1.5})) && !vertical_h.contains(vec({0.1, 1.0})) &&
              !vertical_h.contains(vec({0.0, 2.1})),
          "hull of a vertical segment: the segment");
    check(aux_same_points(vertical_h.vertices(), {{0.0, 0.0}, {0.0, 2.0}}),
          "hull of a vertical segment: its ends");
    const Polytope oblique(Tensor({{0.0, 0.0}, {2.0, 2.0}, {1.0, 1.0}}));
    check(aux_same_points(oblique.compact("all").vertices(), {{0.0, 0.0}, {2.0, 2.0}}),
          "hull of an oblique segment: its ends");
    // collinear points in space, and a planar polygon in space
    const Polytope line3(Tensor({{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {0.5, 0.5, 0.5}}));
    const Polytope line3_h = line3.compact("all");
    check(line3_h.contains(vec({0.25, 0.25, 0.25})) && !line3_h.contains(vec({0.25, 0.25, 0.3})) &&
              !line3_h.contains(vec({1.1, 1.1, 1.1})),
          "hull of collinear points in space: the segment");
    check(aux_same_points(line3_h.vertices(), {{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}}),
          "hull of collinear points in space: its ends");
    const Polytope plane3(
        Tensor({{0.0, 0.0, 1.0}, {1.0, 0.0, 1.0}, {0.0, 1.0, 1.0}, {1.0, 1.0, 1.0}}));
    const Polytope plane3_h = plane3.compact("all");
    check(plane3_h.contains(vec({0.5, 0.5, 1.0})) && !plane3_h.contains(vec({0.5, 0.5, 1.1})),
          "hull of coplanar points in space: the square");
    check(aux_same_points(plane3_h.vertices(),
                          {{0.0, 0.0, 1.0}, {1.0, 0.0, 1.0}, {0.0, 1.0, 1.0}, {1.0, 1.0, 1.0}}),
          "hull of coplanar points in space: its corners");
    // in one dimension: the ends
    const Polytope line1(Tensor({{3.0}, {-1.0}, {0.5}}));
    check(aux_same_points(line1.compact("all").vertices(), {{-1.0}, {3.0}}),
          "hull in one dimension: the ends");
}

/// The vertices of halfspace polytopes with equalities and of unbounded or empty ones.
void vertices_of_halfspaces() {
    // the unit square in the plane z = 0 of space: four vertices
    const Polytope square(
        Tensor({{1.0, 0.0, 0.0}, {-1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, -1.0, 0.0}}),
        vec({1.0, 0.0, 1.0, 0.0}), Tensor({{0.0, 0.0, 1.0}}), vec({0.0}));
    check(aux_same_points(square.vertices(),
                          {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {1.0, 1.0, 0.0}}),
          "an equality in a box: the four corners of the face");
    // two equalities leave a segment on a line of space
    const Polytope segment(Tensor({{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}}), vec({2.0, 0.0}),
                           Tensor({{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}}), vec({0.0, 1.0}));
    check(aux_same_points(segment.vertices(), {{0.0, 1.0, 0.0}, {0.0, 1.0, 2.0}}),
          "two equalities: the ends of the segment");
    // an equality bounds what the rows leave open: x = y with |x| <= 1
    const Polytope diagonal(Tensor({{1.0, 0.0}, {-1.0, 0.0}}), vec({1.0, 1.0}),
                            Tensor({{1.0, -1.0}}), vec({0.0}));
    check(aux_same_points(diagonal.vertices(), {{-1.0, -1.0}, {1.0, 1.0}}),
          "an equality closes the open direction: the ends of the diagonal");
    // an unbounded polytope has no vertex list
    check(test::raises([&] { Polytope(Tensor({{1.0, 0.0}}), vec({1.0})).vertices(); },
                       Error::special_error),
          "an unbounded polytope: refused");
    // an empty one has none
    check(Polytope(Tensor({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}),
                   vec({0.0, -1.0, 1.0, 1.0}))
                  .vertices()
                  .size(-2) == 0,
          "an empty polytope: no vertices");
    // a 1D polytope with a single equality, and with no bound at one side
    check(aux_same_points(
              Polytope(Tensor::zeros({0, 1}), Tensor::zeros({0}), Tensor({{2.0}}), vec({3.0}))
                  .vertices(),
              {{1.5}}),
          "1D: an equality alone: its solution");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    hulls_of_degenerate_point_sets();
    vertices_of_halfspaces();
    return test::finish("polytope vertices special");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
