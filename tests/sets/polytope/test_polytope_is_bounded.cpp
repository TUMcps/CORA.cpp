// test_polytope_is_bounded - Polytope::is_bounded: whether the set is bounded
//
// Property: the random polytopes with the box |x| <= 3 are bounded, a halfspace is not
// Regression: the polytope of a zonotope (test_plot_cont_set) and its projections are proved
//           bounded, though rounding tilts their facets and the solver's basis misses one

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/isBounded.m
// PROPERTY: contSet/@polytope/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "polytope_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Bounded and unbounded sets of both forms and in one dimension.
void boundedness(const std::string &b) {
    check(test::square_h().is_bounded() && test::square_v().is_bounded(), b + ": the square");
    check(test::triangle_h().is_bounded(), b + ": the triangle");
    // one halfspace, a strip and R^n are unbounded
    const Polytope halfspace(Tensor({{1.0, 0.0}}), vec({1.0}));
    const Polytope strip(Tensor({{1.0, 0.0}, {-1.0, 0.0}}), vec({1.0, 1.0}));
    check(!halfspace.is_bounded() && !strip.is_bounded() && !Polytope::inf(2).is_bounded(),
          b + ": a halfspace, a strip and R^n");
    check(Polytope::empty(2).is_bounded(), b + ": the empty set is bounded");
    // one dimension: the vertices and the rows
    const double inf = std::numeric_limits<double>::infinity();
    check(!Polytope(Tensor::from_data({0.0, inf}, {2, 1})).is_bounded(),
          b + ": 1D: a vertex at Inf");
    check(Polytope(Tensor::from_data({0.0, 1.0}, {2, 1})).is_bounded(), b + ": 1D: a segment");
    check(!Polytope(Tensor({{-1.0}}), vec({0.0})).is_bounded(), b + ": 1D: a half-line");
    check(Polytope(Tensor({{-1.0}, {1.0}}), vec({0.0, 1.0})).is_bounded(), b + ": 1D: [0, 1]");
    // a batch of vertex sets
    check(Polytope(Tensor::ones({3, 4, 2})).is_bounded(), b + ": a batch of vertices");
}

/// Random polytopes are bounded, and so their support function is finite along any direction.
void properties(const std::string &b) {
    Rng rng(4);
    bool bounded = true, finite = true;
    for (int n = 2; n <= 4; ++n) {
        const Polytope P = test::random_polytope(rng, n, 2 * n);
        bounded = bounded && P.is_bounded();
        finite = finite && std::isfinite(test::support(P, test::random_direction(rng, n)));
    }
    check(bounded && finite, b + ": random polytopes with the box |x| <= 3 are bounded");
}

/// The polytope of a zonotope of the plotting test and its projections: proved bounded.
void tilted(const std::string &b) {
    const Zonotope Z(vec({1.0, 0.0, 2.0}),
                     Tensor({{1.0, 0.3, 0.0}, {0.2, 0.8, 0.1}, {0.0, 0.2, 0.9}, {0.4, -0.3, 0.5}}));
    bool bounded = Polytope(Z).is_bounded();
    for (const std::vector<int64_t> &dims :
         std::vector<std::vector<int64_t>>{{0, 1}, {0, 2}, {1, 2}}) {
        bounded = bounded && Polytope(Z.project(dims).as<Zonotope>()).is_bounded();
    }
    check(bounded, b + ": the polytope of a zonotope and its projections are bounded");
}

/// Rows of eight directions in space, each eight times up to 1e-9, all at distance one: of nearly
/// equal rows the solver may weigh two that no combination of theirs makes the cost.
Polytope nearly_equal_rows(std::uint64_t seed) {
    Rng rng(seed);
    const std::vector<double> base = rng.normal(24, 1.0), noise = rng.normal(192, 1e-9);
    std::vector<double> A;
    for (std::size_t i = 0; i < 64; ++i) {
        std::vector<double> a(3);
        for (std::size_t j = 0; j < 3; ++j) {
            a[j] = base[3 * (i % 8) + j] + noise[3 * i + j];
        }
        const double length = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        for (const double x : a) {
            A.push_back(x / length);
        }
    }
    return {Tensor::from_data(A, {64, 3}), Tensor::ones({64})};
}

/// While the programs are checked, the bounds of a polytope with nearly equal rows are proved too.
void nearly_equal() {
    for (std::uint64_t seed = 1640; seed < 1650; ++seed) {
        const Polytope P = nearly_equal_rows(seed);
        const bool bounded = P.is_bounded();
        const LinProgCheckScope checked("on");
        check(P.is_bounded() == bounded,
              "is_bounded: nearly equal rows, seed " + std::to_string(seed));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        boundedness(b);
        properties(b);
        tilted(b);
    });
    nearly_equal();
    // a batch of halfspaces needs a program per member
    check(test::raises([] { Polytope(Tensor::ones({3, 2, 2}), Tensor::ones({3, 2})).is_bounded(); },
                       Error::not_supported),
          "is_bounded: halfspaces of a batch");
    ChecksScope off(false);
    check(test::square_h().is_bounded(), "is_bounded: the same with the checks off");
    return test::finish("polytope is_bounded");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
