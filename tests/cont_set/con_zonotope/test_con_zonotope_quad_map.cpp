// test_con_zonotope_quad_map - ConZonotope::quad_map: an enclosure of a quadratic map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/quadMap.m
// PROPERTY: contSet/@conZonotope/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_zonotope_testing.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The image x' Q x of every column of the points, as a row.
Tensor aux_image(const Tensor &Q, const Tensor &x) { return x.multiply(Q.matmul(x)).sum(0, true); }

/// Hand-computed: x^2 for x in [-1, 1] has the center 1/2 and two generators 1/2 (the square and
/// the linear term, which is 0); a constraint x1 + x2 = 0 stays on the linear block.
void quad_map_known(const std::string &b) {
    const ConZonotope unit(vec({0.0}), Tensor({{1.0}}));
    const ConZonotope r = unit.quad_map({Tensor({{1.0}})});
    check(close(r.c().expand_dims(-1), {0.5}, 0) &&
              close(r.generators().matrix_transpose(), {0.5, 0}, 0),
          b + ": x^2");
    const ConZonotope a(vec({0.0}), Tensor({{1.0}, {1.0}}), Tensor({{1.0, 1.0}}), vec({0.0}));
    const ConZonotope q = a.quad_map({Tensor({{1.0}})});
    check(close(q.A(), {0, 0, 1, 1, 0}, 0) && close(q.b(), {0}, 0),
          b + ": the constraint on the linear block");
    const ConZonotope plain(vec({1.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const ConZonotope m = plain.quad_map(plain, {Tensor({{1.0, 0.0}, {0.0, 1.0}})});
    // [c G]' [c G] has the center 1 and the entries of the products in column order
    check(close(m.c().expand_dims(-1), {1}, 0) &&
              m.generators().matrix_transpose().shape() == Shape{1, 8},
          b + ": the mixed map");
}

/// Stated property: the image of every sampled point (pair) is in the enclosure.
void quad_map_property(const std::string &b) {
    cora::Rng rng(45);
    for (int k = 0; k < 3; ++k) {
        const ConZonotope cz = test::random_con_zonotope(rng, 2, 3, 1);
        const ConZonotope other = test::random_con_zonotope(rng, 2, 3, 1);
        const std::vector<Tensor> Q{Tensor({{1.0, 0.5}, {-1.0, 2.0}}),
                                    Tensor({{0.0, 1.0}, {1.0, 0.0}})};
        const Tensor x = test::sample_points(cz, rng, 10), y = test::sample_points(other, rng, 10);
        const ConZonotope r = cz.quad_map(Q);
        const ConZonotope mixed = cz.quad_map(other, Q);
        const Tensor images = Tensor::concat({aux_image(Q[0], x), aux_image(Q[1], x)}, 0);
        check(r.contains(images.matrix_transpose()).all(), b + ": the single map encloses");
        const Tensor cross = Tensor::concat(
            {x.multiply(Q[0].matmul(y)).sum(0, true), x.multiply(Q[1].matmul(y)).sum(0, true)}, 0);
        check(mixed.contains(cross.matrix_transpose()).all(), b + ": the mixed map encloses");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        quad_map_known(b);
        quad_map_property(b);
    });
    const ConZonotope a(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}));
    check(test::raises([&] { a.quad_map({Tensor({{1.0}})}); }, Error::dimension_mismatch),
          "quad_map: a matrix of the wrong size");
    check(test::raises([&] { a.quad_map({}); }, Error::dimension_mismatch), "quad_map: no matrix");
    ChecksScope off(false);
    check(a.quad_map({Tensor({{1.0, 0.0}, {0.0, 1.0}})}).dim() == 1, "quad_map: checks off");
    return test::finish("con_zonotope quad_map");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
