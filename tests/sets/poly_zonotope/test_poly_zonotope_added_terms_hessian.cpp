// test_poly_zonotope_added_terms_hessian - PolyZonotope added_terms_hessian: the weighted Hessian
//
// With multipliers (1, 2) the Hessian of f0 + 2 f1 of the fixed polynomial is [10 4; 4 0]; the
// multipliers are the variables after the factors.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/addedTermsHessian.m
// PROPERTY: contSet/@polyZonotope/addedTermsHessian.m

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
        const std::vector<std::vector<Expr>> H = P.added_terms_hessian();
        const std::vector<double> x = {0.5, -1.0, 1.0, 2.0};
        check(close(H[0][0].eval(x), 10.0) && close(H[0][1].eval(x), 4.0), b + ": first row");
        check(close(H[1][0].eval(x), 4.0) && H[1][1].is_zero(), b + ": second row");
        check(P.added_terms_hessian(std::vector<int64_t>{1}, {2}).size() == 1,
              b + ": b a parameter");
        // at random factors and multipliers l: l0 [6 0; 0 0] + l1 [2 2; 2 0]
        Rng rng(4);
        const double l0 = rng.uniform(-1.0, 1.0), l1 = rng.uniform(-1.0, 1.0);
        check(close(H[0][0].eval({0.1, 0.2, l0, l1}), 6.0 * l0 + 2.0 * l1, 1e-12) &&
                  close(H[0][1].eval({0.1, 0.2, l0, l1}), 2.0 * l1, 1e-12),
              b + ": random multipliers");
        check(test::raises([&] { P.added_terms_hessian(std::vector<int64_t>{2}); },
                           Error::wrong_value),
              b + ": a factor missing");
    });
    ChecksScope off(false);
    check(aux_set().added_terms_hessian().size() == 2, "added_terms_hessian: checks off");
    return test::finish("poly_zonotope added_terms_hessian");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
