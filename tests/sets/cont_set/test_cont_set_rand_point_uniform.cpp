// test_cont_set_rand_point_uniform - uniform random points by walks, and points of the boundary

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Adrian Kulmburg, Severin Prenitzer
// CORA: contSet/@polytope/randPoint_.m
// CORA: contSet/@zonotope/randPoint_.m
// CORA: contSet/@conZonotope/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const std::vector<std::string> kWalks = {"uniform", "uniform:hitAndRun", "uniform:billiardWalk",
                                         "uniform:ballWalk"};

/// The sets with walks: a hexagon in every class.
std::vector<Set> hexagons() {
    const Zonotope Z(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.5, 0.5}}));
    return {Z, Polytope(Z),
            ConZonotope(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.5, 0.5}, {0.0, 0.0}}),
                        Tensor({{0.0, 0.0, 0.0, 1.0}}), vec({0.0})),
            ZonoBundle({Z, Z})};
}

/// The points of a walk lie in the set, spread over it, and the seed repeats them.
void walks(const std::string &b) {
    for (const Set &S : hexagons()) {
        for (const std::string &type : kWalks) {
            const std::string name = b + ": " + S.class_name() + " " + type;
            Rng rng(11), again(11);
            const int64_t N = b == "eigen" ? 400 : 20;
            const Tensor P = S->rand_point(N, type, rng);
            check(P.shape() == Shape{N, 2} && S->contains(P, "exact", 1e-7).all(),
                  name + ": inside");
            check(S->rand_point(N, type, again).data() == P.data(), name + ": repeatable");
            if (b == "eigen") {
                // uniform: the mean is the center, the share right of it one half
                const Tensor mean = P.mean(0);
                check(test::close(mean, {1.0, 2.0}, 0.25), name + ": the mean");
                double right = 0;
                for (int64_t k = 0; k < N; ++k) {
                    right += P.data()[std::size_t(2 * k)] > 1.0 ? 1.0 : 0.0;
                }
                check(std::abs(right / double(N) - 0.5) < 0.15, name + ": the halves");
            }
        }
    }
}

/// Flat sets are walked in their span, a point repeats itself.
void flat_sets() {
    Rng rng(4);
    const Zonotope Z(vec({1.0, 0.0, 0.0}),
                     Tensor({{1.0, 1.0, 0.0}, {0.0, 1.0, 1.0}, {1.0, 2.0, 1.0}}));
    for (const Set &S : {Set(Z), Set(Polytope(Z)), Set(ConZonotope(Z))}) {
        for (const std::string &type : kWalks) {
            const Tensor P = S->rand_point(20, type, rng);
            check(S->contains(P, "exact", 1e-6).all(), S.class_name() + " flat: " + type);
            check(P.slice(0, 0, 1).data() != P.slice(0, 1, 2).data(),
                  S.class_name() + " flat moves: " + type);
        }
    }
    const Zonotope point(vec({1.0, 2.0}), Tensor({{0.0, 0.0}}));
    for (const auto *type : {"uniform", "uniform:ballWalk", "boundary", "radius", "gaussian"}) {
        check(test::close(point.rand_point(2, type, rng), {1.0, 2.0, 1.0, 2.0}),
              std::string("a point: ") + type);
    }
    // two independent generators: uniform factors
    const Zonotope square(vec({0.0, 0.0}), Tensor::eye(2));
    check(square.contains(square.rand_point(50, "uniform", rng)).all(), "a parallelotope");
}

/// Boundary points attain the support function of a facet, points of 'radius' lie inside.
void boundary() {
    Rng rng(9);
    // parallel generators, which CORA's points can miss the boundary with
    const Zonotope Z(vec({0.0, 0.0, 1.0}),
                     Tensor({{1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}));
    const std::vector<double> P = Z.rand_point(60, "boundary", rng).data();
    for (std::size_t k = 0; k < P.size(); k += 3) {
        check(test::close(std::abs(P[k]), 3.0) || test::close(std::abs(P[k + 1]), 1.0) ||
                  test::close(std::abs(P[k + 2] - 1.0), 1.0),
              "a point of the boundary");
    }
    check(Z.contains(Z.rand_point(60, "radius", rng), "exact", 1e-9).all(), "radius: inside");
    const Tensor line =
        Zonotope(vec({1.0}), Tensor({{1.0}, {-1.0}})).rand_point(9, "boundary", rng);
    for (const double x : line.data()) {
        check(test::close(std::abs(x - 1.0), 2.0), "the ends of a line");
    }
}

/// A wrong type and an unbounded set.
void refused() {
    Rng rng(1);
    using test::raises;
    const Zonotope Z(vec({0.0, 0.0}), Tensor::eye(2));
    check(raises([&] { Z.rand_point(2, "other", rng); }, Error::wrong_value), "an unknown type");
    const Polytope half(Tensor({{1.0, 0.0}}), vec({1.0}));
    check(raises([&] { half.rand_point(2, "uniform", rng); }, Error::special_error),
          "uniform on an unbounded set");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { walks(b); });
    flat_sets();
    boundary();
    refused();
    return test::finish("cont_set rand_point uniform");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
