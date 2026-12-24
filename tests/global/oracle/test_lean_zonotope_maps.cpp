// test_lean_zonotope_maps - origin, project_high_dim, representsa and the splits of
//
// Zonotope against the CORALean oracle
//
// The oracle splits along a generator of Z (CORA.cpp: split(N, max_order) with no reduction) and
// returns the halves c - g/2 first; CORA's splitLongestGen lists c + g/2 first, so its halves
// are compared swapped.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zonotope/origin.m
// ORACLE: contSet/@zonotope/projectHighDim_.m
// ORACLE: contSet/@zonotope/representsa_.m
// ORACLE: contSet/@zonotope/split.m
// ORACLE: contSet/@zonotope/splitFirstGen.m
// ORACLE: contSet/@zonotope/splitLongestGen.m
// ORACLE: contSet/@contSet/origin.m
// ORACLE: contSet/@contSet/projectHighDim.m
// ORACLE: contSet/@contSet/representsa.m
// ORACLE: contSet/@contSet/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;


namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    const std::vector<std::pair<int, int>> sizes{{2, 3}, {5, 30}, {20, 50}};

    // up to 5 dimensions: the oracle's enclosure of the 20-dimensional origin does not return
    oracle::run("zonotope.origin", [&](oracle::Random &) {
        for (const int n : {1, 2, 5}) {
            oracle::check(Zonotope::origin(n), lean::Zonotope::origin(n));
        }
    });

    oracle::run("zonotope.projectHighDim", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m);
            std::vector<int64_t> dims(n); // the states reversed into the last n of n + 3
            for (int i = 0; i < n; ++i) {
                dims[i] = n + 2 - i;
            }
            oracle::check(Z.project_high_dim(n + 3, dims),
                          lean::Zonotope(Z).project_high_dim(n + 3, dims));
        }
    });

    oracle::run("zonotope.representsa", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Tensor zeros = Tensor::zeros({m, n}), c = rnd.point(n);
            const Zonotope random = rnd.zonotope(n, m), point(c, zeros),
                           origin(c.zeros_like(), zeros);
            for (const char *type : {"point", "origin"}) {
                for (const Zonotope &Z : {random, point, origin}) {
                    oracle::check(Z.representsa(type, 0.0), lean::Zonotope(Z).representsa(type));
                }
            }
            // an interval: a box with a zero generator, one with a tiny entry off the axis, a point
            std::vector<double> axis(static_cast<std::size_t>((m + 1) * n), 0.0);
            for (int64_t i = 0; i < m; ++i) {
                axis[static_cast<std::size_t>(i * n + i % n)] = 1.0 + double(i);
            }
            std::vector<double> skew = axis;
            skew[1] = n > 1 ? 0x1p-1000 : skew[1];
            const Zonotope aligned(c, Tensor::from_data(axis, {m + 1, n})),
                tiny(c, Tensor::from_data(skew, {m + 1, n}));
            for (const Zonotope &Z : {random, point, aligned, tiny}) {
                const bool theirs = lean::Zonotope(Z).representsa("interval");
                oracle::check(Z.representsa("interval"), theirs);
                oracle::check(Z.representsa("interval", 0.0), theirs);
            }
        }
    });

    oracle::run("zonotope.split", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m);
            // splits at the first and the last generator
            for (const int64_t gen : {int64_t(0), int64_t(m - 1)}) {
                oracle::check(Z.split(gen, 1000), lean::Zonotope(Z).split(gen));
            }
        }
    });

    oracle::run("zonotope.splitFirstGen", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m);
            oracle::check(Z.split_first_gen(), lean::Zonotope(Z).split_first_gen());
        }
    });

    oracle::run("zonotope.splitLongestGen", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m);
            const auto mine = Z.split_longest_gen();
            oracle::check(std::pair{mine.second, mine.first},
                          lean::Zonotope(Z).split_longest_gen());
        }
    });
    // a generator above the tolerance: not a point
    oracle::run("zonotope.representsa", [](oracle::Random &) {
        const Zonotope Z(Tensor({1.0, 2.0}), Tensor({{0.05, 0.0}}));
        oracle::check(Z.representsa("point", 0x1p-10), lean::Zonotope(Z).representsa("point"));
    });
    // two generators are no capsule, three in the plane no parallelotope
    oracle::run("zonotope.representsa", [](oracle::Random &) {
        const Zonotope Z(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
        const Zonotope W(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}));
        // (the oracle serves neither type)
        test::check(!Z.representsa("capsule"), "representsa: capsule");
        test::check(!W.representsa("parallelotope") && Z.representsa("parallelotope"),
                    "representsa: parallelotope");
    });
    return test::finish("lean zonotope maps");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
