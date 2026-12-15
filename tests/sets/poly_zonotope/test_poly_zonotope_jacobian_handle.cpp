// test_poly_zonotope_jacobian_handle - PolyZonotope jacobian_handle: the exact derivatives
//
// The entries are the derivatives of the fixed polynomial at a point; a zero derivative is the
// constant 0; a parameter is not differentiated along.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/jacobianHandle.m
// PROPERTY: contSet/@polyZonotope/jacobianHandle.m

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
        const PolyZonotope P = aux_set();
        const std::vector<std::vector<Expr>> J = P.jacobian_handle();
        const std::vector<double> x = {0.5, -1.0};
        check(close(J[0][0].eval(x), 4.0) && J[0][1].is_zero(), b + ": the first row");
        check(close(J[1][0].eval(x), -1.0) && close(J[1][1].eval(x), 1.0), b + ": the second row");
        const std::vector<std::vector<Expr>> K = P.jacobian_handle(std::vector<int64_t>{1}, {2});
        check(K[1].size() == 1 && close(K[1][0].eval(x), -1.0), b + ": b as a parameter");
        // at random factors: the derivatives of f0 = 1 + a + 3 a^2 and f1 = 2 a b + a^2
        Rng rng(4);
        const double a = rng.uniform(-1.0, 1.0), c = rng.uniform(-1.0, 1.0);
        check(close(J[0][0].eval({a, c}), 1.0 + 6.0 * a, 1e-12) &&
                  close(J[1][0].eval({a, c}), 2.0 * c + 2.0 * a, 1e-12) &&
                  close(J[1][1].eval({a, c}), 2.0 * a, 1e-12),
              b + ": random factors");
        check(test::raises([&] { P.jacobian_handle(std::vector<int64_t>{1}); }, Error::wrong_value),
              b + ": a factor missing");
    });
    ChecksScope off(false);
    check(aux_set().jacobian_handle().size() == 2, "jacobian_handle: checks off");
    return test::finish("poly_zonotope jacobian_handle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
