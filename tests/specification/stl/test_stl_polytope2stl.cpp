// test_stl_polytope2stl - the formula that a state lies in a polytope

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/polytope2stl.m
// PROPERTY: specification/@stl/polytope2stl.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/specification/stl.h"
#include "stl_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using cora::sets::Polytope;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the formula holds exactly at the grid states in P.
bool agrees(const Stl &phi, const Polytope &P) {
    for (const auto &s : stl_test::states()) {
        if (stl_test::holds(phi, s) != static_cast<bool>(P.contains(test::vec(s)))) {
            return false;
        }
    }
    return true;
}

/// The rows of a polytope, equality rows, the property on random polytopes, invalid inputs.
void run(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    const Polytope P(Tensor::from_data({1, 0, 0, -1}, {2, 2}), Tensor::from_data({2, 1}, {2}));
    const Stl phi = Stl::polytope2stl(x, P);
    check(phi.to_string() == "((x1 <= 2) & (-1*x2 <= 1))",
          b + ": the rows, got " + phi.to_string());
    check(agrees(phi, P), b + ": the same states");
    // an equality row is two comparisons
    const Polytope E(Tensor::from_data({1, 1}, {1, 2}), Tensor::from_data({1}, {1}),
                     Tensor::from_data({1, -1}, {1, 2}), Tensor::from_data({0}, {1}));
    check(agrees(Stl::polytope2stl(x, E), E), b + ": with an equality row");
    // random polytopes on the grid: half-integer coefficients and offsets meet its points
    Rng rng(11);
    bool all = true;
    for (int k = 0; k < 30; ++k) {
        double u[6];
        rng.uniform(u, 6, -2.0, 2.0);
        std::vector<double> a(u, u + 4), c(u + 4, u + 6);
        for (double &v : a) {
            v = static_cast<double>(static_cast<int>(2 * v)) / 2;
        }
        const Polytope R(Tensor::from_data(a, {2, 2}), Tensor::from_data(c, {2}));
        all = all && agrees(Stl::polytope2stl(x, R), R);
    }
    check(all, b + ": random polytopes");
    // a row of zeros is a constant
    const Polytope Z(Tensor::from_data({0, 0}, {1, 2}), Tensor::from_data({-1}, {1}));
    check(Stl::polytope2stl(x, Z).to_string() == "false", b + ": 0 <= -1 is false");
    check(test::raises([&] { (void)Stl::polytope2stl(StlExpr::variables("x", 3), P); },
                       Error::wrong_value),
          b + ": three expressions");
    ChecksScope off(false);
    check(agrees(Stl::polytope2stl(x, P), P), b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_polytope2stl");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
