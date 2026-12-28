// test_zonotope_facet_generators - the facets of a zonotope, and few around it

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Matthias Althoff
// CORA: contSet/@zonotope/polytope.m
// CORA: contSet/@zonotope/split.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/polytope/polytope.h"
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

/// The outer polytopes hold the zonotope, "tight" is the smaller one; a box is its own.
void outer(const std::string &b) {
    Rng rng(6);
    const Zonotope Z(vec({1.0, 0.0, 0.0}),
                     Tensor({{1.0, 0.2, 0.0}, {2.0, 1.9, 0.1}, {0.0, 0.5, 0.5}, {0.1, 0.0, 0.3}}));
    const Polytope tight = Z.polytope("outer:tight"), volume = Z.polytope("outer:volume");
    check(tight.contains(Z, "exact", 1e-9) && volume.contains(Z, "exact", 1e-9), b + ": outer");
    for (int k = 0; k < 20; ++k) {
        const std::vector<double> d = test::random_direction(rng, 3);
        check(test::support(tight, d) <= test::support(volume, d) + 1e-7, b + ": tight");
    }
    // the diagonal segment with a little width: the turned box is far smaller
    const Zonotope thin(vec({0.0, 0.0}), Tensor({{1.0, 1.0}, {-0.1, 0.1}}));
    check(test::close(thin.polytope("outer:volume").support_function(vec({1.0, -1.0})).item(), 0.2),
          b + ": the box in the principal axes");
    const Zonotope box(vec({0.0, 0.0}), Tensor({{2.0, 0.0}, {0.0, 1.0}}));
    check(test::close(box.polytope("outer:tight").support_function(vec({1.0, 1.0})).item(), 3.0),
          b + ": a box");
    check(Polytope(Z, "outer:volume").contains(Z, "exact", 1e-9), b + ": the constructor");
    check(test::raises([&] { Z.polytope("inner"); }, Error::wrong_value), b + ": unknown");
}

/// The generators of the rows of C are orthogonal to them; parallel generators give no row.
void facets(const std::string &b) {
    const Zonotope Z(vec({0.0, 0.0, 0.0}),
                     Tensor({{1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.3, 0.2, 1.0}}));
    const auto facets = Z.facet_generators();
    const Polytope P = Z.polytope();
    check(facets.size() == 5 && P.A().size(0) == 10, b + ": 6 pairs, one of them parallel");
    for (std::size_t i = 0; i < facets.size(); ++i) {
        for (const int64_t j : facets[i]) {
            const Tensor along = P.A()
                                     .slice(0, int64_t(i), int64_t(i) + 1)
                                     .matmul(Z.generators().slice(0, j, j + 1).matrix_transpose());
            check(test::close(along.item(), 0.0), b + ": row " + std::to_string(i));
        }
    }
    check(Zonotope(vec({0.0, 0.0}), Tensor({{1.0, 1.0}})).facet_generators().empty(),
          b + ": a flat zonotope");
    check(Zonotope(vec({0.0}), Tensor({{1.0}})).facet_generators().empty(), b + ": a line");
    const ChecksScope off(false);
    check(Z.facet_generators() == facets, b + ": the same with the checks off");
}

/// The two bundles cover the zonotope, each on its side of the cut.
void bundles(const std::string &b) {
    Rng rng(3);
    const Zonotope Z(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.5, 0.5}}));
    const auto [lower, upper] = Z.split_bundle(vec({3.0, 4.0}));
    const Tensor X = Z.rand_point(200, rng);
    const std::vector<double> in1 = lower.contains(X, "exact", 1e-9).tensor().data(),
                              in2 = upper.contains(X, "exact", 1e-9).tensor().data();
    for (std::size_t k = 0; k < in1.size(); ++k) {
        check(in1[k] + in2[k] >= 1.0, b + ": a point in one of them");
    }
    // the box around Z along (0.6, 0.8) is centered at Z
    check(test::close(lower.support_function(vec({0.6, 0.8})).item(), 2.2, 1e-7), b + ": the cut");
    check(test::close(-upper.support_function(vec({-0.6, -0.8})).item(), 2.2, 1e-7),
          b + ": the cut from above");
    check(test::raises([&] { Z.split_bundle(vec({0.0, 0.0})); }, Error::wrong_value), b + ": zero");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        outer(b);
        facets(b);
        bundles(b);
    });
    return test::finish("zonotope facets and outer polytopes");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
