// test_con_zonotope_vertices - ConZonotope::vertices: the vertices of a constrained zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/vertices_.m
// PROPERTY: contSet/@conZonotope/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_zonotope_testing.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the vertices have the corner (x, y).
bool aux_has(const std::vector<std::vector<double>> &polygon, double x, double y) {
    for (const std::vector<double> &p : polygon) {
        if (close(p[0], x, 1e-9) && close(p[1], y, 1e-9)) {
            return true;
        }
    }
    return false;
}

/// Hand-computed: the six corners of the hexagon, the ends of a segment, the corners of a square.
void vertices_known(const std::string &b) {
    const std::vector<std::vector<double>> hex =
        test::vertex_rows(Set(test::hexagon())->vertices());
    check(hex.size() == 6 && aux_has(hex, 1, 0) && aux_has(hex, 1, -1) && aux_has(hex, 0, -1) &&
              aux_has(hex, -1, 0) && aux_has(hex, -1, 1) && aux_has(hex, 0, 1),
          b + ": the hexagon");
    const ConZonotope segment(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {1.0, 1.0}}),
                              Tensor({{1.0, 1.0}}), vec({0.0}));
    const std::vector<std::vector<double>> ends = test::vertex_rows(Set(segment)->vertices());
    check(ends.size() == 2 && aux_has(ends, 0, 1) && aux_has(ends, 0, -1), b + ": a segment");
    const ConZonotope square(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    check(Set(square)->vertices().size(-2) == 4, b + ": without constraints: the zonotope's");
    check(Set(ConZonotope::empty(2))->vertices().size(-2) == 0, b + ": the empty set has none");
    const ConZonotope plane(vec({0.0, 0.0, 0.0}),
                            Tensor({{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}),
                            Tensor({{1.0, 1.0, 1.0}}), vec({0.0}));
    check(Set(plane)->vertices().size(-2) == 6, b + ": the cube cut by a plane: six corners");
}

/// Stated property: every sampled point is inside the polygon (left of every edge).
void vertices_property(const std::string &b) {
    Rng rng(74);
    const ConZonotope cz = test::random_con_zonotope(rng, 2, 4, 2);
    const std::vector<std::vector<double>> polygon = test::vertex_rows(Set(cz)->vertices());
    const Tensor points = test::sample_points(cz, rng, 30);
    const std::vector<double> xy = points.data();
    bool inside = true;
    for (int64_t k = 0; k < 30; ++k) {
        for (std::size_t i = 0; i < polygon.size(); ++i) {
            const std::vector<double> &p = polygon[i], &q = polygon[(i + 1) % polygon.size()];
            const double cross =
                (q[0] - p[0]) * (xy[30 + k] - p[1]) - (q[1] - p[1]) * (xy[k] - p[0]);
            inside = inside && cross >= -1e-9;
        }
    }
    check(inside, b + ": the sampled points are inside the polygon");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        vertices_known(b);
        vertices_property(b);
    });
    ChecksScope off(false);
    check(Set(test::hexagon())->vertices().size(-2) == 6, "vertices: the same with the checks off");
    return test::finish("con_zonotope vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
