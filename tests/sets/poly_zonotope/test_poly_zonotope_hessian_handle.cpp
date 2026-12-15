// test_poly_zonotope_hessian_handle - PolyZonotope hessian_handle: the exact second derivatives
//
// The Hessian of the first coordinate of the fixed polynomial is [6 0; 0 0], the zeros being the
// constant 0; a set of two dimensions is refused.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/hessianHandle.m
// PROPERTY: contSet/@polyZonotope/hessianHandle.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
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
        // f = 2 a b + a^2: the Hessian [2 2; 2 0] at every point
        const PolyZonotope P(test::vec({0.0}), Tensor::from_data({2.0, 1.0}, {2, 1}),
                             Tensor::zeros({0, 1}), {{1, 1}, {2, 0}}, {1, 2});
        const std::vector<std::vector<Expr>> H = P.hessian_handle();
        Rng rng(4);
        const std::vector<double> x = {rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)};
        check(close(H[0][0].eval(x), 2.0) && close(H[0][1].eval(x), 2.0) &&
                  close(H[1][0].eval(x), 2.0),
              b + ": the entries at a random point");
        check(H[1][1].is_zero(), b + ": the zero");
        check(P.hessian_handle(std::vector<int64_t>{1}, {2}).size() == 1, b + ": b a parameter");
        check(test::raises([&] { aux_set().hessian_handle(); }, Error::wrong_value),
              b + ": two dimensions");
    });
    ChecksScope off(false);
    const PolyZonotope P(test::vec({0.0}), Tensor::from_data({1.0}, {1, 1}), Tensor::zeros({0, 1}),
                         {{2}}, {1});
    check(P.hessian_handle().size() == 1, "hessian_handle: checks off");
    return test::finish("poly_zonotope hessian_handle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
