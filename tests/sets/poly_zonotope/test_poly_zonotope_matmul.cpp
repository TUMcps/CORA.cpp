// test_poly_zonotope_matmul - matmul, times and their exact forms of two polynomial zonotopes
//
// The points of exact_times and exact_matmul at shared factor values are the products of the
// points; matmul and times hold every product of independent points, also of a set with itself.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polyZonotope/matMap.m
// PROPERTY: contSet/@polyZonotope/matMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "poly_zonotope_testing.h"
#include "testing.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random set of elements (rows, cols) without independent generators.
PolyZonotope random_matrices(Rng &rng, int64_t rows, int64_t cols) {
    const PolyZonotope V = test::random_poly(rng, rows * cols);
    return with_tensor_shape(PolyZonotope(V.center(), V.generators(),
                                          V.center().zeros_like({0, V.dim()}), V.exponents(),
                                          V.ids()),
                             Shape{rows, cols});
}

/// The point of P at alpha as a matrix of the elements.
Tensor at(const PolyZonotope &P, const std::map<int64_t, double> &alpha) {
    return P.shaped(Tensor::from_data(test::point(P, alpha, {}), {P.dim()}));
}

/// The exact forms: one factor for one identifier.
void exact(const std::string &b) {
    Rng rng(9);
    const PolyZonotope A = random_matrices(rng, 2, 3), B = random_matrices(rng, 3, 2);
    const std::map<int64_t, double> alpha = {{1, 0.4}, {2, -0.7}};
    const PolyZonotope P = A.exact_matmul(B), E = A.exact_times(A);
    check(P.tensor_shape() == Shape({2, 2}) && E.tensor_shape() == Shape({2, 3}),
          b + ": the shapes");
    check(P.ids() == A.ids(), b + ": the identifiers stay");
    check(close(at(P, alpha), at(A, alpha).matmul(at(B, alpha)), 1e-12), b + ": the product");
    check(close(at(E, alpha), at(A, alpha).multiply(at(A, alpha)), 1e-12), b + ": entry by entry");
}

/// The independent forms hold the products of independent points.
void independent(const std::string &b) {
    Rng rng(10);
    const PolyZonotope A = random_matrices(rng, 2, 2);
    const PolyZonotope P = A.matmul(A), T = A.times(A);
    check(P.ids().size() == 2 * A.ids().size(), b + ": the second set has new identifiers");
    for (int k = 0; k < 10; ++k) {
        const std::map<int64_t, double> x = {{1, rng.uniform(-1.0, 1.0)},
                                             {2, rng.uniform(-1.0, 1.0)}},
                                        y = {{1, rng.uniform(-1.0, 1.0)},
                                             {2, rng.uniform(-1.0, 1.0)}};
        const Tensor product = at(A, x).matmul(at(A, y)).reshape({1, 4});
        const Tensor entries = at(A, x).multiply(at(A, y)).reshape({1, 4});
        const auto vectors = [](const PolyZonotope &S) {
            return with_tensor_shape(S, Shape{S.dim()}).zonotope();
        };
        check(test::inside(vectors(P), product), b + ": a matrix product lies in the set");
        check(test::inside(vectors(T), entries), b + ": an entrywise one, too");
    }
}

/// Other operands and wrong shapes.
void operands(const std::string &b) {
    Rng rng(11);
    const PolyZonotope A = random_matrices(rng, 2, 3);
    const Zonotope Z(Tensor::ones({6}), Tensor::ones({2, 6}));
    check(A.times(with_tensor_shape(Z, Shape{2, 3})).tensor_shape() == Shape({2, 3}),
          b + ": a zonotope");
    const Interval I(Tensor::zeros({3}), Tensor::ones({3}));
    check(A.matmul(I).dim() == 2 && A.exact_matmul(I).dim() == 2, b + ": an interval of vectors");
    check(test::raises([&] { A.matmul(A); }, Error::dimension_mismatch, "matrix product"),
          b + ": the inner axes differ");
    check(test::raises([&] { A.times(random_matrices(rng, 3, 2)); }, Error::dimension_mismatch,
                       "broadcast"),
          b + ": shapes that do not broadcast");
    check(test::raises([&] { A.times(ConZonotope(Z)); }, Error::noops, "PolyZonotope"),
          b + ": another class");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        exact(b);
        independent(b);
        operands(b);
    });
    ChecksScope off(false);
    Rng rng(12);
    const PolyZonotope A = random_matrices(rng, 2, 2);
    check(A.matmul(A).tensor_shape() == Shape({2, 2}), "matmul: checks off");
    return test::finish("poly_zonotope matmul");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
