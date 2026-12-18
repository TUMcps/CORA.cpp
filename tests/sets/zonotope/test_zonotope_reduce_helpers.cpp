// test_zonotope_reduce_helpers - the picks, boxes, k-means and rotations of the reductions
//
// Hand cases of the choice of the generators to reduce, the box in given directions, the k-means
// centers of two clearly separated groups and the rotation that shrinks the box of a turned square.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reduceGirard.m
// CORA: contSet/@zonotope/private/priv_kmeansFilter.m
// CORA: contSet/@zonotope/private/priv_evaluateRotations.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "sets/zonotope/private/priv.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        // the picked generators: zero ones are dropped, the smallest metric is picked first
        const Tensor G({{1.0, 0.0}, {0.0, 0.0}, {2.0, 2.0}, {0.0, 3.0}, {0.5, 0.25}});
        const auto [stay, picked] = priv_picked_generators(G, 1);
        check(close(picked, Tensor({{1.0, 0.0}, {0.0, 3.0}, {0.5, 0.25}, {2.0, 2.0}}), 0.0),
              b + ": the picked generators, smallest metric first");
        check(stay.shape()[0] == 0, b + ": none stays at order 1");
        const auto [few, none] = priv_picked_generators(G, 2);
        check(none.shape()[0] == 0 && few.shape()[0] == 4, b + ": few enough");
        // the helpers of the choice
        check(priv_smallest({3.0, 1.0, 2.0, 1.0}, 2) == std::vector<int64_t>({1, 3}),
              b + ": the smallest first, a tie to the first");
        check(priv_complement(5, {1, 3}) == std::vector<int64_t>({0, 2, 4}),
              b + ": the complement");
        check(close(priv_stack_rows(Tensor({{1.0, 2.0}}), Tensor({{3.0, 4.0}})),
                    Tensor({{1.0, 2.0}, {3.0, 4.0}}), 0.0),
              b + ": stacked rows");
        // the box in the directions (1, 0), (1, 1): g = (1, 2) = -1 (1, 0) + 2 (1, 1)
        const Tensor P({{1.0, 0.0}, {1.0, 1.0}});
        check(close(priv_box_in_directions(P, Tensor({{1.0, 2.0}})),
                    Tensor({{1.0, 0.0}, {2.0, 2.0}}), 1e-12),
              b + ": the box scales the directions by the sums of the coordinates");
        // k-means: two separated groups give the two group means
        const Tensor points({{0.0, 0.0}, {0.2, 0.0}, {10.0, 10.0}, {10.2, 10.0}});
        const Tensor centers = priv_kmeans_filter(points, 2);
        const std::vector<double> c = centers.data();
        const bool first_low = c[0] < 5.0;
        check(std::abs(c[first_low ? 0 : 2] - 0.1) < 1e-9 &&
                  std::abs(c[first_low ? 2 : 0] - 10.1) < 1e-9,
              b + ": the centers of two groups");
        // rotations: a square turned by 0.3 rad is shrunk by turning it back
        const double a = 0.3;
        std::vector<double> turned;
        for (const auto &p : std::vector<std::vector<double>>{{0, 0}, {1, 0}, {1, 1}, {0, 1}}) {
            turned.push_back(std::cos(a) * p[0] - std::sin(a) * p[1]);
            turned.push_back(std::sin(a) * p[0] + std::cos(a) * p[1]);
        }
        const Rotation r = priv_evaluate_rotations(Tensor::from_data(turned, {4, 2}), 0.05);
        check(r.axis == 0 && r.direction == -1 && r.improvement > 0.0,
              b + ": turning the square back shrinks its box");
    });
    return test::finish("zonotope reduce_helpers");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
