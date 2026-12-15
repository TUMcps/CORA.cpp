// test_poly_zonotope_fhandle - PolyZonotope fhandle: the polynomial as expressions
//
// The expressions evaluate to the polynomial of a fixed set at a point, in the order of the
// identifiers given; identifiers that miss a factor or repeat are refused.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/fhandle.m
// PROPERTY: contSet/@polyZonotope/fhandle.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "poly_zonotope_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using cora::tensor::Expr;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The set f0 = 1 + a + 3 a^2, f1 = 2 a b + a^2 on the factors a (id 1) and b (id 2).
PolyZonotope aux_set() {
    const Tensor G = Tensor::from_data({1.0, 0.0, 0.0, 2.0, 3.0, 1.0}, {3, 2});
    return {test::vec({1.0, 0.0}), G, Tensor::zeros({0, 2}), {{1, 0}, {1, 1}, {2, 0}}, {1, 2}};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const PolyZonotope P = aux_set();
        const std::vector<Expr> f = P.fhandle();
        check(close(f[0].eval({0.5, -1.0}), 2.25) && close(f[1].eval({0.5, -1.0}), -0.75),
              b + ": the values at (a, b) = (0.5, -1)");
        const std::vector<Expr> g = P.fhandle(std::vector<int64_t>{2, 1});
        check(close(g[1].eval({-1.0, 0.5}), -0.75), b + ": the variables in the given order");
        // a random set: the expressions are its points at the factors
        Rng rng(4);
        const PolyZonotope R = test::random_poly(rng, 2);
        const double a = rng.uniform(-1.0, 1.0), c = rng.uniform(-1.0, 1.0);
        const std::vector<Expr> h = R.fhandle();
        const std::vector<double> x = test::point(R, {{1, a}, {2, c}}, {});
        check(close(h[0].eval({a, c}), x[0], 1e-12) && close(h[1].eval({a, c}), x[1], 1e-12),
              b + ": the points of a random set");
        check(test::raises([&] { P.fhandle(std::vector<int64_t>{1}); }, Error::wrong_value),
              b + ": a factor missing");
        check(test::raises([&] { P.fhandle(std::vector<int64_t>{1, 1, 2}); }, Error::wrong_value),
              b + ": a repeated identifier");
    });
    ChecksScope off(false);
    check(aux_set().fhandle().size() == 2, "fhandle: checks off");
    return test::finish("poly_zonotope fhandle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
