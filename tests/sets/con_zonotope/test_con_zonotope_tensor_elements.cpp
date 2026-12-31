// test_con_zonotope_tensor_elements - constrained zonotopes of tensors: products, sums, reduce

// Authors:       Claude Sonnet 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA's sets hold column vectors.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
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
void same(const ConZonotope &S, const ConZonotope &V, const Shape &shape, const std::string &what) {
    check(S.tensor_shape() == shape, what + ": the shape");
    check(close(S.c(), V.c(), 1e-12) && close(S.generators(), V.generators(), 1e-12) &&
              close(S.A(), V.A(), 1e-12) && close(S.b(), V.b(), 1e-12),
          what + ": the numbers of the vector set");
}

/// Products, sums, scaling, reduce and the conversions; the constraints stay.
void operations(const std::string &b) {
    cora::Rng rng(4);
    const Shape shape{2, 3, 4};
    const Tensor A = random_of(rng, {2, 7}), rhs = A.matmul(random_of(rng, {7, 1})).squeeze(-1);
    const Tensor c = random_of(rng, shape), G = random_of(rng, {7, 2, 3, 4});
    const ConZonotope S = ConZonotope::tensor(c, G, A, rhs * 0.1, shape);
    const ConZonotope V = with_tensor_shape(S, Shape{});
    const Tensor left = random_of(rng, {5, 3}), right = random_of(rng, {4, 2});
    same(S.linear_map(left), V.linear_map(whole(left, shape, false)), {2, 5, 4}, b + ": M X");
    same(S.matmul_right(right), V.linear_map(whole(right, shape, true)), {2, 3, 2}, b + ": X M");
    // a shaped point, sums, reduce, factors and conversions
    const Tensor x = random_of(rng, shape), v = x.reshape({24});
    same(S.plus(x), V.plus(v), shape, b + ": a point");
    same(S.plus(S), V.plus(V), shape, b + ": a sum");
    same(S.plus(Zonotope::tensor(c, G, shape)), V.plus(Zonotope(V.c(), V.generators())), shape,
         b + ": with a zonotope");
    same(S.reduce(1), V.reduce(1), shape, b + ": reduce");
    const Set t = static_cast<const ContSet &>(S).times(x);
    const Set u = static_cast<const ContSet &>(V).times(v);
    same(t.as<ConZonotope>(), u.as<ConZonotope>(), shape, b + ": factors");
    check(S.zonotope().tensor_shape() == shape && S.interval().tensor_shape() == shape &&
              ConZonotope(Zonotope::tensor(c, G, shape)).tensor_shape() == shape,
          b + ": the conversions keep the shape");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { operations(b); });
    return test::finish("con_zonotope tensor elements");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
