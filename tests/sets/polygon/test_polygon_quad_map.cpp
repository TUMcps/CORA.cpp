// test_polygon_quad_map - the quadratic map of polygons holds the images of their points

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/quadMap.m
// PROPERTY: contSet/@polygon/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The square [1, 2]^2 and [0, 1] x [3, 4].
Polygon box(double x, double y) {
    return Polygon(Tensor({{x, y}, {x + 1, y}, {x + 1, y + 1}, {x, y + 1}}));
}

/// Whether (x' Q_i y) of random points of P and S lie in the image.
bool holds(const Polygon &image, const Polygon &P, const Polygon &S, const std::vector<Tensor> &Q,
           bool same) {
    Rng rng(3);
    const std::vector<double> x = P.rand_point(200, rng).data();
    const std::vector<double> y = same ? x : S.rand_point(200, rng).data();
    std::vector<double> images;
    for (std::size_t i = 0; i < 200; ++i) {
        for (const Tensor &Qi : Q) {
            const std::vector<double> q = Qi.data();
            images.push_back(x[2 * i] * (q[0] * y[2 * i] + q[1] * y[2 * i + 1]) +
                             x[2 * i + 1] * (q[2] * y[2 * i] + q[3] * y[2 * i + 1]));
        }
    }
    return image.contains(Tensor::like(image.like(), images, {200, 2})).all();
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const Polygon P = box(1, 1), S = box(0, 3);
        const std::vector<Tensor> Q = {Tensor({{1.0, 0.0}, {0.0, 0.0}}),
                                       Tensor({{0.0, 0.0}, {0.0, 1.0}})};
        check(holds(P.quad_map(Q), P, P, Q, true), b + ": the images of one polygon");
        check(holds(P.quad_map(S, Q), P, S, Q, false), b + ": the images of two polygons");
        check(Polygon::empty().quad_map(Q).num_pieces() == 0, b + ": the empty polygon");
    });
    check(test::raises([] { box(0, 0).quad_map({Tensor({{1.0}})}); }, Error::wrong_value),
          "quad_map: Q of the wrong size");
    ChecksScope off(false);
    check(box(0, 0)
                  .quad_map({Tensor({{1.0, 0.0}, {0.0, 1.0}}), Tensor({{0.0, 1.0}, {1.0, 0.0}})})
                  .num_pieces() > 0,
          "quad_map with the checks off");
    return test::finish("polygon quad map");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
