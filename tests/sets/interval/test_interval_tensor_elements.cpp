// test_interval_tensor_elements - intervals of tensors: products, sums, points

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

/// S has the bounds of V and the shape.
void same(const Interval &S, const Interval &V, const Shape &shape, const std::string &what) {
    check(S.tensor_shape() == shape, what + ": the shape");
    check(close(S.inf(), V.inf(), 1e-12) && close(S.sup(), V.sup(), 1e-12),
          what + ": the bounds of the vector set");
}

/// M X, X M, sums and points, for one set and a batch.
void operations(const std::string &b) {
    cora::Rng rng(6);
    const Shape shape{2, 3, 4};
    for (const Shape &batch : {Shape{}, Shape{5}}) {
        Shape of = batch;
        for (const int64_t size : shape) {
            of.push_back(size);
        }
        const Tensor lower = random_of(rng, of);
        const Interval S = Interval::tensor(lower, lower + 0.5, shape);
        const Interval V = with_tensor_shape(S, Shape{});
        const Tensor left = random_of(rng, {5, 3}), right = random_of(rng, {4, 2});
        same(S.linear_map(left), V.linear_map(whole(left, shape, false)), {2, 5, 4}, b + ": M X");
        same(S.matmul(right), V.linear_map(whole(right, shape, true)), {2, 3, 2}, b + ": X M");
        const Tensor x = random_of(rng, shape), v = x.reshape({24});
        same(S + x, V + v, shape, b + ": a point");
        same(S.minus(x), V.minus(v), shape, b + ": minus a point");
        same(S.plus(S), V.plus(V), shape, b + ": a sum");
        same(S.times(x), V.times(v), shape, b + ": factors");
        check(Zonotope(S).tensor_shape() == shape, b + ": as a zonotope");
    }
    // bounds of one number per channel are added to every entry
    const Interval S = Interval::tensor(Tensor::zeros(shape), Tensor::zeros(shape), shape);
    const Interval tint = Interval::tensor(Tensor::from_data({-1.0, -2.0}, {2, 1, 1}),
                                           Tensor::from_data({1.0, 2.0}, {2, 1, 1}), {2, 1, 1});
    const Interval sum = S.plus(tint);
    check(sum.tensor_shape() == shape && close(sum.sup().sum().item(), 36.0),
          b + ": the sum of two shapes");
    // of the rank 2 an interval matrix
    const Tensor m = Tensor::zeros({2, 3});
    check(Interval::tensor(m, m, {2, 3}).elem_rank() == 2, b + ": rank 2 is a matrix");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { operations(b); });
    return test::finish("interval tensor elements");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
