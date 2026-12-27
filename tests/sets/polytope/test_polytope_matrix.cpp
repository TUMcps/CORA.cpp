// test_polytope_matrix - matrix polytopes (Polytope::matrix): their operations
//
// Products with matrices and numbers, sums and products of matrix polytopes by hand, batches, the
// empty set, the refused inputs, and on random sets: sums and products of members lie in them.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matPolytope/matPolytope.m
// CORA: matrixSet/@matPolytope/dim.m
// CORA: matrixSet/@matPolytope/size.m
// CORA: matrixSet/@matPolytope/display.m
// CORA: matrixSet/@matPolytope/getPrintSetInfo.m
// CORA: matrixSet/@matPolytope/isempty.m
// CORA: matrixSet/@matPolytope/mtimes.m
// CORA: matrixSet/@matPolytope/plus.m
// CORA: matrixSet/@matPolytope/simplePlus.m
// PROPERTY: matrixSet/@matPolytope/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The two matrices [1 2; 0 1] and [1 3; -1 2] of CORA's example.
Polytope aux_example() {
    return Polytope::matrix(Tensor::from_data({1, 2, 0, 1, 1, 3, -1, 2}, Shape{2, 2, 2}));
}

/// p random matrices (p, r, c) of entries in [-1, 1].
Tensor aux_random(Rng &rng, int64_t p, int64_t r, int64_t c) {
    std::vector<double> values(static_cast<std::size_t>(p * r * c));
    rng.uniform(values.data(), values.size(), -1.0, 1.0);
    return Tensor::from_data(values, Shape{p, r, c});
}

/// A random convex combination (r, c) of the vertex matrices of A.
Tensor aux_member(Rng &rng, const Polytope &A) {
    const Tensor W = A.vertex_matrices();
    std::vector<double> weights(static_cast<std::size_t>(W.size(0)));
    rng.uniform(weights.data(), weights.size(), 0.0, 1.0);
    double total = 0.0;
    for (const double x : weights) {
        total += x;
    }
    Tensor sum = W.slice(0, 0, 1).squeeze(0) * (weights[0] / total);
    for (std::size_t k = 1; k < weights.size(); ++k) {
        sum = sum + W.slice(0, int64_t(k), int64_t(k) + 1).squeeze(0) * (weights[k] / total);
    }
    return sum;
}

/// Whether the matrix X (r, c) is in the matrix polytope A.
bool aux_holds(const Polytope &A, const Tensor &X) {
    const Tensor stacked = X.matrix_transpose().reshape({1, A.dim()}).squeeze(0);
    return A.contains(stacked, "exact", 1e-9).all();
}

/// The shape of the elements, the empty set and the display.
void aux_shapes() {
    const Polytope A = aux_example();
    check(A.elem_rank() == 2 && A.elem_shape() == Shape{2, 2} && A.dim() == 4, "shape of A");
    // no vertex: the empty matrix set
    const Polytope none = Polytope::matrix(Tensor::zeros({0, 2, 2}));
    check(none.representsa("emptySet") && none.dim(1) == 2, "no vertex is the empty set");
    check(!A.representsa("emptySet") && !A.representsa("point"), "two vertices are no point");
    check(Polytope::matrix(Tensor::zeros({1, 2, 2})).representsa("origin"), "the zero matrix");
    check(A.display().find("matrices") != std::string::npos, "display names matrices");
}

/// Maps and numbers.
void aux_maps() {
    const Polytope A = aux_example();
    const Tensor M({{2.0, 0.0}, {0.0, -1.0}});
    check(close(A.linear_map(M).vertex_matrices(),
                Tensor::from_data({2, 4, 0, -1, 2, 6, 1, -2}, Shape{2, 2, 2})),
          "M X for every vertex");
    check(close(A.matmul_right(M).vertex_matrices(),
                Tensor::from_data({2, -2, 0, -1, 2, -3, -2, -2}, Shape{2, 2, 2})),
          "X M for every vertex");
    const Tensor two = Tensor::from_data({2.0}, Shape{1, 1});
    check(close(A.linear_map(two).vertex_matrices(), A.vertex_matrices() * 2.0) &&
              close(A.matmul_right(two).vertex_matrices(), A.vertex_matrices() * 2.0),
          "a 1 x 1 matrix scales");
}

/// Sums and products of two sets.
void aux_sums() {
    const Polytope A = aux_example();
    const Polytope B = Polytope::matrix(Tensor::from_data({0, 0, 0, 0, 1, 1, 1, 1}, {2, 2, 2}));
    // the vertex of the second set varies fastest
    const Polytope S = A.plus(B);
    check(S.elem_rank() == 2 && S.V().size(0) == 4 &&
              close(S.V(), Tensor({{1, 0, 2, 1}, {2, 1, 3, 2}, {1, -1, 3, 2}, {2, 0, 4, 3}})),
          "all sums of the vertices");
    const Tensor shift({{1.0, 0.0}, {0.0, 1.0}}), two = Tensor::from_data({2.0}, Shape{1, 1});
    check(close(A.plus(shift).vertex_matrices(), A.vertex_matrices() + shift.expand_dims(0)),
          "plus a matrix");
    check(close(A.plus(two).vertex_matrices(), A.vertex_matrices() + two.expand_dims(0)),
          "plus a number");
    // a 1 x 1 matrix polytope is a set of numbers, as CORA
    const Polytope s = Polytope::matrix(two.expand_dims(0));
    check(close(A.matmul(s).vertex_matrices(), A.vertex_matrices() * 2.0) &&
              close(s.matmul(A).vertex_matrices(), A.vertex_matrices() * 2.0) &&
              close(A.plus(s).vertex_matrices(), A.vertex_matrices() + two.expand_dims(0)),
          "a 1 x 1 matrix polytope");
    check(A.matmul(B).V().size(0) == 4, "all products of the vertices");
}

/// A batch of two sets.
void aux_batches() {
    const Polytope A = aux_example();
    const Polytope batch = Polytope::matrix(Tensor::concat(
        {A.vertex_matrices().expand_dims(0), (A.vertex_matrices() * 2.0).expand_dims(0)}, 0));
    const Tensor M({{2.0, 0.0}, {0.0, -1.0}});
    check(batch.matmul(batch).V().shape() == Shape{2, 4, 4} &&
              batch.plus(batch).V().shape() == Shape{2, 4, 4} &&
              batch.linear_map(M).vertex_matrices().shape() == Shape{2, 2, 2, 2},
          "batches");
}

/// Sums and products of members lie in the results.
void aux_properties() {
    Rng rng(11);
    for (int trial = 0; trial < 5; ++trial) {
        const Polytope A = Polytope::matrix(aux_random(rng, 3, 2, 3));
        const Polytope B = Polytope::matrix(aux_random(rng, 2, 3, 2));
        const Tensor X = aux_member(rng, A), Y = aux_member(rng, B);
        check(aux_holds(A.matmul(B), X.matmul(Y)), "the product of two members");
        const Polytope C = Polytope::matrix(aux_random(rng, 3, 2, 3));
        check(aux_holds(A.plus(C), X + aux_member(rng, C)), "the sum of two members");
    }
}

/// The refused inputs.
void aux_errors() {
    const Polytope A = aux_example();
    const Polytope v(Tensor({{1.0, 2.0}, {3.0, 4.0}}));
    check(
        raises([] { Polytope::matrix(Tensor::zeros({2, 2})); }, Error::wrong_input_in_constructor),
        "one matrix is no list of vertices");
    check(raises([&] { A.plus(v); }, Error::dimension_mismatch), "plus: matrix and vector");
    check(raises([&] { v.plus(A); }, Error::dimension_mismatch), "plus: vector and matrix");
    check(raises([&] { A.plus(Tensor::zeros({3, 3})); }, Error::dimension_mismatch), "plus: shape");
    check(raises([&] { A.linear_map(Tensor::zeros({2, 3})); }, Error::dimension_mismatch), "map");
    check(raises([&] { A.matmul_right(Tensor::zeros({3, 2})); }, Error::dimension_mismatch),
          "matmul_right");
    check(raises([&] { A.matmul(v); }, Error::dimension_mismatch), "matmul: a vector set");
    check(raises([&] { A.dim(3); }, Error::wrong_value), "dim(3)");
    ChecksScope off(false);
    check(A.matmul(A).V().size(0) == 4, "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_shapes();
        aux_maps();
        aux_sums();
        aux_batches();
        aux_properties();
    });
    aux_errors();
    return test::finish("polytope matrix");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
