// test_zonotope_vertices - zonotope vertices: exact corners in the plane, in space and beyond

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Daniel Heß
// CORA: contSet/@zonotope/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The signed area of the rows of a planar vertex tensor, positive counter-clockwise.
double area(const Tensor &V) {
    const std::vector<std::vector<double>> p = test::vertex_rows(V);
    double a = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const std::vector<double> &u = p[i], &v = p[(i + 1) % p.size()];
        a += u[0] * v[1] - v[0] * u[1];
    }
    return a / 2;
}

/// Whether the vertices of Z reach its support function in random directions.
bool reaches_the_support(const Zonotope &Z, const Tensor &V, cora::Rng &rng) {
    bool ok = true;
    for (int k = 0; k < 20; ++k) {
        const std::vector<double> d = test::random_direction(rng, int(Z.dim()));
        ok = ok && close(test::vertex_support(V, d), test::support(Z, d), 1e-9);
    }
    return ok;
}

/// The corners attain the support function in every direction, and run counter-clockwise.
void vertices_in_the_plane(const std::string &b) {
    cora::Rng rng(8);
    const Zonotope Z = Zonotope::generate_random(rng, 2, std::nullopt, 4);
    const Tensor V = Z.vertices();
    check(V.shape() == Shape{8, 2}, b + ": two vertices per generator direction, (8, 2)");
    check(area(V) > 0, b + ": counter-clockwise");
    check(reaches_the_support(Z, V, rng), b + ": corners reach the support function");
}

/// In space: m (m - 1) + 2 corners for generic generators, each attaining the support function.
void vertices_in_space(const std::string &b) {
    cora::Rng rng(8);
    for (int m : {3, 4, 7}) {
        const Zonotope Z = Zonotope::generate_random(rng, 3, std::nullopt, m);
        const Tensor V = Z.vertices();
        check(V.size(-2) == int64_t(m) * (m - 1) + 2,
              b + ": m (m - 1) + 2 corners for m = " + std::to_string(m));
        check(reaches_the_support(Z, V, rng), b + ": corners reach the support function in 3D");
    }
}

/// In one and in four dimensions the extreme points of the sum.
void vertices_in_other_dimensions(const std::string &b) {
    cora::Rng rng(3);
    const Zonotope Z1(test::vec({1}), Tensor({{0.5}, {-2.0}}));
    check(close(Z1.vertices(), {3.5, -1.5}) || close(Z1.vertices(), {-1.5, 3.5}),
          b + ": a segment of the line");
    const Zonotope cube(test::vec({0, 0, 0, 0}), Tensor::eye(4));
    check(cube.vertices().shape() == Shape{16, 4}, b + ": the 16 corners of a cube in 4D");
    const Zonotope Z = Zonotope::generate_random(rng, 4, std::nullopt, 5);
    const Tensor V = Z.vertices();
    check(V.size(-2) == 30, b + ": 2 (C(4,0) + C(4,1) + C(4,2) + C(4,3)) = 30 corners for m = 5");
    check(reaches_the_support(Z, V, rng), b + ": corners reach the support function in 4D");
}

/// Without generators the zonotope is a point; parallel generators leave points on an edge.
void vertices_of_degenerate_zonotopes(const std::string &b) {
    const Zonotope point(test::vec({1, 2}), Tensor::zeros({1, 2}));
    check(point.vertices().size(-2) == 1, b + ": a point has one vertex");
    const Zonotope segment(test::vec({0, 0}), Tensor({{1, 0}, {2, 0}}));
    // as CORA: the ends -3 and 3 of the segment, and the points -1 and 1 between them
    check(close(segment.vertices(), {-3, 0, -1, 0, 3, 0, 1, 0}, 0),
          b + ": parallel generators make a segment");
    // short and almost parallel generators are neither dropped nor merged
    const Zonotope thin(test::vec({0, 0}), Tensor({{1.0, 0.0}, {0.0, 0x1p-60}}));
    check(thin.vertices().size(-2) == 4, b + ": a generator of length 2^-60 counts");
    const Zonotope narrow(test::vec({0, 0}), Tensor({{1.0, 0.0}, {1.0, 0x1p-45}}));
    check(narrow.vertices().size(-2) == 4, b + ": directions 2^-45 apart are two");
    const Zonotope bar(test::vec({0, 0, 0}), Tensor({{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0}}));
    check(bar.vertices().size(-2) == 12, b + ": a cube with a diagonal bar has 12 corners");
    const Zonotope flat(test::vec({0, 0, 0}), Tensor({{1, 0, 0}, {0, 1, 0}}));
    check(flat.vertices().size(-2) == 4, b + ": two generators in space make a square");
}

/// A batch: one tensor, the member with fewer corners repeating its last.
void vertices_of_a_batch(const std::string &b) {
    const Zonotope Z(Tensor({{0.0, 0.0}, {5.0, 5.0}}),
                     Tensor::from_data({1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 2.0, 0.0}, {2, 2, 2}));
    const Tensor V = Z.vertices();
    check(V.shape() == Shape{2, 4, 2}, b + ": (batch, p, n) with p the larger count");
    const std::vector<std::vector<double>> second = test::vertex_rows(V, 1);
    check(second[0] != second[1] && second.size() == 4, b + ": the segment with its inner points");
}

/// A matrix zonotope is refused; with the checks off the vertices are the same.
void checks_and_their_switch() {
    const Zonotope M = Zonotope::matrix(Tensor({{1.0, 0.0}, {0.0, 1.0}}),
                                        Tensor::from_data({1.0, 0.0, 0.0, 1.0}, {1, 2, 2}));
    check(test::raises([&] { M.vertices(); }, Error::not_supported), "vertices: a matrix set");
    const Zonotope S = Zonotope(Tensor({1.0, 0.0}), Tensor({{0.5, 0.0}, {0.0, 0.5}}));
    const Tensor on = S.vertices();
    ChecksScope off(false);
    check(close(S.vertices(), on, 0), "vertices: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        vertices_in_the_plane(b);
        vertices_in_space(b);
        vertices_in_other_dimensions(b);
        vertices_of_degenerate_zonotopes(b);
        vertices_of_a_batch(b);
    });
    checks_and_their_switch();
    return test::finish("zonotope vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
