// test_poly_zonotope_tensor_elements - polynomial zonotopes whose elements are tensors
//
// Every operation that knows the shape gives the numbers of the set of vectors and keeps the shape;
// a product M X is NumPy's matmul of every element; sums of two shapes broadcast.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA's sets hold column vectors.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "poly_zonotope_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The set with the numbers of V and the shape (2, 3), and V itself.
PolyZonotope shaped(const PolyZonotope &V) { return with_tensor_shape(V, Shape{2, 3}); }

/// S has the numbers of V and keeps the shape.
void same(const PolyZonotope &S, const PolyZonotope &V, const std::string &what) {
    check(S.tensor_shape() == Shape({2, 3}), what + ": the shape");
    check(close(S.center(), V.center()) && close(S.generators(), V.generators()) &&
              close(S.independent_generators(), V.independent_generators()),
          what + ": the numbers of the vectors");
    check(S.exponents() == V.exponents(), what + ": the exponents");
}

/// The constructor with a shape and the operations that keep it.
void operations(const std::string &b) {
    Rng rng(5);
    const PolyZonotope V = test::random_poly(rng, 6);
    const PolyZonotope T = PolyZonotope::tensor(
        V.center().reshape({2, 3}), V.generators().reshape({V.num_dependent(), 2, 3}),
        V.independent_generators().reshape({2, 2, 3}), V.exponents(), V.ids(), Shape{2, 3});
    same(T, V, b + " tensor");
    // the operations that keep the elements
    const PolyZonotope S = shaped(V);
    same(S.reduce(1), V.reduce(1), b + " reduce");
    same(S.compact(), V.compact(), b + " compact");
    same(S.compact("states"), V.compact("states"), b + " compact states");
    same(S.compact_gens(), V.compact_gens(), b + " compact_gens");
    const Tensor half = Tensor::from_data({0.5}, {1});
    same(S.get_subset({1}, half), V.get_subset({1}, half), b + " get_subset");
    check(S.restructure().tensor_shape() == S.tensor_shape(), b + ": restructure");
    check(S.restructure("reduceGirard", 1).tensor_shape() == S.tensor_shape(),
          b + ": restructure by a method");
    check(S.plus(V.center()).tensor_shape() == S.tensor_shape(), b + ": a shift");
    same(S.plus(S), V.plus(V).replace_id(S.plus(S).ids()), b + " plus");
    same(S.exact_plus(S), V.exact_plus(V), b + " exact_plus");
    // conversions and the operations of vectors
    const Zonotope Z = S.zonotope();
    check(Z.elem_rank() == 2 &&
              close(Z.generators().reshape({Z.nr_generators(), 6}), V.zonotope().generators()),
          b + ": the zonotope is that of the vectors, a matrix zonotope of the shape");
    check(PolyZonotope(Z).tensor_shape() == S.tensor_shape(), b + ": and back");
    const Interval I = S.interval();
    check(I.elem_rank() == 2 && PolyZonotope(I).tensor_shape() == S.tensor_shape(),
          b + ": an interval matrix and back");
    check(close(S.support_function(V.center()), V.support_function(V.center())),
          b + ": an operation of vectors");
    check(S.contains(V.center(), "approx").all(), b + ": contains");
    check(S.linear_map(Interval::matrix(V.center().eye_like(6), V.center().eye_like(6))).dim() == 6,
          b + ": an interval matrix maps the vectors");
}

/// M X, X M, scaling and a sum of two shapes.
void maps(const std::string &b) {
    Rng rng(6);
    const PolyZonotope V = test::random_poly(rng, 6);
    const PolyZonotope S = shaped(V);
    const Tensor M = test::normal(rng, 4, 2), N = test::normal(rng, 3, 5);
    const PolyZonotope left = S.linear_map(M), right = S.matmul_right(N);
    check(left.tensor_shape() == Shape({4, 3}) && right.tensor_shape() == Shape({2, 5}),
          b + ": the shapes of the products");
    check(close(left.center(), M.matmul(V.center().reshape({2, 3})).reshape({12})) &&
              close(right.center(), V.center().reshape({2, 3}).matmul(N).reshape({10})),
          b + ": NumPy's matmul");
    check(close(left.generators().reshape({V.num_dependent(), 4, 3}),
                M.matmul(V.generators().reshape({V.num_dependent(), 2, 3}))),
          b + ": of every generator");
    // a one-axis operand, a wrong one, scaling
    check(S.linear_map(test::normal(rng, 1, 2).reshape({2})).tensor_shape().empty(),
          b + ": a one-axis v takes its axis");
    check(test::raises([&] { S.linear_map(test::normal(rng, 2, 5)); }, Error::dimension_mismatch,
                       "columns for elements"),
          b + ": a matrix that does not fit");
    check(close(S.times(2.0).as<PolyZonotope>().center(), V.center() * 2.0) &&
              S.times(2.0).as<PolyZonotope>().tensor_shape() == S.tensor_shape(),
          b + ": times a number");
    check(S.uminus().as<PolyZonotope>().tensor_shape() == S.tensor_shape(), b + ": -S");
    // sums of two shapes
    const PolyZonotope column = PolyZonotope::tensor(
        Tensor::from_data({1.0, 2.0}, {2, 1}), Tensor::from_data({3.0, 4.0}, {1, 2, 1}),
        Tensor::zeros({0, 2, 1}), {{1}}, PolyZonotope::fresh_ids(1), Shape{2, 1});
    const PolyZonotope sum = S.plus(column), other = column.plus(S);
    check(sum.tensor_shape() == Shape({2, 3}) && other.tensor_shape() == Shape({2, 3}) &&
              sum.num_dependent() == V.num_dependent() + 1,
          b + ": two shapes broadcast, a generator stays one");
    check(S.exact_plus(column).tensor_shape() == Shape({2, 3}), b + ": exact_plus, too");
}

/// With the checks off the result is the same.
void checks_switch() {
    Rng rng(7);
    const PolyZonotope S = shaped(test::random_poly(rng, 6));
    ChecksScope off(false);
    check(S.linear_map(Tensor::ones({2, 2})).tensor_shape() == Shape({2, 3}) &&
              S.plus(Tensor::ones({6})).tensor_shape() == Shape({2, 3}),
          "tensor elements: checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        operations(b);
        maps(b);
    });
    checks_switch();
    return test::finish("poly_zonotope tensor_elements");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
