// test_zono_bundle_vertices - ZonoBundle::vertices in two and three dimensions, exactly

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "zono_bundle_testing.h"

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

/// The members [-2, 2] x [-1, 1] and [-1, 3] x [-1, 1] meet in [-1, 2] x [-1, 1]; in space two
/// cubes meet in a cube.
void vertices_known(const std::string &b) {
    const Zonotope A(vec({0.0, 0.0}), Tensor({{2.0, 0.0}, {0.0, 1.0}}));
    const Zonotope B(vec({1.0, 0.0}), Tensor({{2.0, 0.0}, {0.0, 1.0}}));
    const std::vector<std::vector<double>> square =
        test::vertex_rows(Set(ZonoBundle({A, B}))->vertices());
    check(square.size() == 4 && aux_has(square, -1, -1) && aux_has(square, 2, -1) &&
              aux_has(square, 2, 1) && aux_has(square, -1, 1),
          b + ": the four corners of the box");
    const Tensor G = Tensor({{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}});
    const Zonotope C(vec({0.0, 0.0, 0.0}), G), D(vec({1.0, 1.0, 1.0}), G);
    check(Set(ZonoBundle({C, D}))->vertices().size(-2) == 8, b + ": the eight corners of the cube");
    check(Set(ZonoBundle::empty(2))->vertices().size(-2) == 0, b + ": the empty set has no vertex");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(vertices_known);
    ChecksScope off(false);
    check(Set(test::two_zonotopes())->vertices().size(-2) >= 4,
          "vertices: the same with the checks off");
    return test::finish("zono_bundle vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
