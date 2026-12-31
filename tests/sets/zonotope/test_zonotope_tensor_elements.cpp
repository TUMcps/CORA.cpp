// test_zonotope_tensor_elements - zonotopes of tensors: products, sums, reduce

// Authors:       Claude Sonnet 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA's sets hold column vectors.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Numbers in [-1, 1] of the shape.
Tensor random_of(cora::Rng &rng, const Shape &shape) {
    std::vector<double> v(std::size_t(shape.numel()));
    rng.uniform(v.data(), v.size(), -1.0, 1.0);
    return Tensor::from_data(v, shape);
}

/// The matrix of all entries of X -> M X (right: X M) for elements (a, h, w).
Tensor whole(const Tensor &M, const Shape &shape, bool right) {
    const int64_t a = shape[0], h = shape[1], w = shape[2];
    const int64_t k = M.shape()[right ? 1 : 0], rows = right ? a * h * k : a * k * w;
    const std::vector<double> m = M.data();
    std::vector<double> out(std::size_t(rows * a * h * w), 0.0);
    for (int64_t c = 0; c < a; ++c) {
        for (int64_t i = 0; i < h; ++i) {
            for (int64_t j = 0; j < w; ++j) {
                for (int64_t l = 0; l < k; ++l) {
                    const int64_t to = right ? (c * h + i) * k + l : (c * k + l) * w + j;
                    const int64_t at = right ? j * k + l : l * h + i;
                    out[std::size_t(to * a * h * w + (c * h + i) * w + j)] = m[std::size_t(at)];
                }
            }
        }
    }
    return Tensor::from_data(out, Shape{rows, a * h * w});
}

/// S has the numbers of V and the shape.
void same(const Zonotope &S, const Zonotope &V, const Shape &shape, const std::string &what) {
    check(S.tensor_shape() == shape, what + ": the shape");
    check(close(S.center(), V.center(), 1e-12) && close(S.generators(), V.generators(), 1e-12),
          what + ": the numbers of the vector set");
}

/// M X and X M against the matrix of all entries, for one set and a batch.
void products(const std::string &b) {
    cora::Rng rng(1);
    const Shape shape{2, 3, 4};
    for (const Shape &batch : {Shape{}, Shape{5}}) {
        Shape of_c = batch, of_G = batch;
        of_G.push_back(7);
        for (const int64_t size : shape) {
            of_c.push_back(size);
            of_G.push_back(size);
        }
        const Zonotope S = Zonotope::tensor(random_of(rng, of_c), random_of(rng, of_G), shape);
        const Zonotope V = with_tensor_shape(S, Shape{});
        const Tensor left = random_of(rng, {5, 3}), right = random_of(rng, {4, 2});
        same(S.linear_map(left), V.linear_map(whole(left, shape, false)), {2, 5, 4}, b + ": M X");
        same(S.matmul_right(right), V.linear_map(whole(right, shape, true)), {2, 3, 2},
             b + ": X M");
        const Interval box = S.interval();
        check(box.tensor_shape() == shape && close(box.inf(), V.interval().inf()) &&
                  close(box.sup(), V.interval().sup()),
              b + ": the interval");
    }
}

/// Sums, scaling and reductions keep the elements.
void sums_and_reductions(const std::string &b) {
    cora::Rng rng(2);
    const Shape shape{2, 3, 4};
    const Zonotope S =
        Zonotope::tensor(random_of(rng, shape), random_of(rng, {60, 2, 3, 4}), shape);
    const Zonotope V = with_tensor_shape(S, Shape{});
    const Tensor x = random_of(rng, shape), v = x.reshape({24});
    same(S.plus(x), V.plus(v), shape, b + ": a point");
    same(S.plus(S), V.plus(V), shape, b + ": a sum");
    same(2.0 * S, 2.0 * V, shape, b + ": scaled");
    same(-S, -V, shape, b + ": negated");
    same(S.reduce(1), V.reduce(1), shape, b + ": reduce");
    same(S.reduce("pca", 1), V.reduce("pca", 1), shape, b + ": reduce by name");
    const Set t = static_cast<const ContSet &>(S).times(x);
    const Set u = static_cast<const ContSet &>(V).times(v);
    same(t.as<Zonotope>(), u.as<Zonotope>(), shape, b + ": factors");
}

/// An operation that maps all entries takes the vectors, not the rows of the tensors.
void maps_of_all_entries(const std::string &b) {
    cora::Rng rng(3);
    const Shape shape{1, 2, 3};
    const Zonotope S = Zonotope::tensor(random_of(rng, shape), random_of(rng, {4, 1, 2, 3}), shape);
    const Zonotope V = with_tensor_shape(S, Shape{});
    const Tensor x = random_of(rng, {6});
    const Set moved = static_cast<const ContSet &>(S).minus(x, S);
    const Set expected = static_cast<const ContSet &>(V).minus(x, V);
    check(close(moved.as<Zonotope>().generators(), expected.as<Zonotope>().generators()),
          b + ": p - S");
}

/// Products with a one-axis v drop its axis; two axes are those of a matrix zonotope.
void one_axis_and_matrices(const std::string &b) {
    cora::Rng rng(4);
    const Shape shape{2, 3, 4};
    const Zonotope S = Zonotope::tensor(random_of(rng, shape), random_of(rng, {5, 2, 3, 4}), shape);
    const Zonotope V = with_tensor_shape(S, Shape{});
    const Tensor v = random_of(rng, {4}), u = random_of(rng, {3});

    // X v and v X: as by v as a matrix, and matrix zonotopes of the two axes that are left
    const Zonotope Sv = S.matmul_right(v), left = S.linear_map(u);
    check(Sv.elem_rank() == 2 && Sv.elem_shape() == Shape{2, 3}, b + ": X v");
    check(left.elem_rank() == 2 && left.elem_shape() == Shape{2, 4}, b + ": v X");
    const Zonotope right = V.linear_map(whole(v.reshape({4, 1}), shape, true));
    check(close(Sv.center().reshape({6}), right.center()), b + ": the numbers of X v");

    // the same kind from both ways, and back to vectors
    const Zonotope M = with_tensor_shape(V, Shape{4, 6});
    check(M.elem_rank() == 2 && M.elem_shape() == Shape{4, 6}, b + ": two axes");
    const Zonotope back = with_tensor_shape(M, Shape{24});
    check(back.elem_rank() == 1 && close(back.generators(), V.generators()), b + ": vectors again");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        products(b);
        sums_and_reductions(b);
        maps_of_all_entries(b);
        one_axis_and_matrices(b);
    });
    return test::finish("zonotope tensor elements");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
