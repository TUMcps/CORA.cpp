// test_lean_matrix_polytope - matrix polytopes against the CORALean oracle
//
// The oracle serves polytopes of vectors, and CORALean's matrix polytope is the polytope of the
// stacked vertices: the sum is compared as polytope.plus of the stacked sets, the interval matrix
// as polytope.interval rebuilt by interval.intervalMatrix, and a numeric factor M or N as
// polytope.mtimes of the block matrix that acts on the stacked columns. The corner matrices of a
// matrix zonotope and of an interval matrix are those of matZonotope.vertices and
// intervalMatrix.vertices, after sorting and without repetitions.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: matrixSet/@matPolytope/plus.m
// ORACLE: matrixSet/@matPolytope/simplePlus.m
// ORACLE: matrixSet/@matPolytope/intervalMatrix.m
// ORACLE: matrixSet/@matZonotope/matPolytope.m
// ORACLE: matrixSet/@intervalMatrix/matPolytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval_matrix.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <set>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;
namespace lean = cora::lean;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random matrix polytope of p vertices (r, c).
Polytope aux_random(oracle::Random &rnd, int64_t p, int64_t r, int64_t c) {
    std::vector<Tensor> vertices;
    vertices.reserve(std::size_t(p));
    for (int64_t k = 0; k < p; ++k) {
        vertices.push_back(rnd.matrix(r, c));
    }
    return Polytope::matrix(Tensor::stack(vertices));
}

/// The vectors (n) read column by column as a matrix (r, n / r).
Tensor aux_unstack(const Tensor &v, int64_t r) {
    return v.reshape({v.numel() / r, r}).matrix_transpose();
}

/// The block matrix that maps the stacked columns of X to those of M X (c blocks of M) or of
/// X N (N' with identity blocks of size r).
Tensor aux_block(const Tensor &M, int64_t blocks, bool right, const Tensor &like) {
    const int64_t a = M.size(0), b = M.size(1);
    const int64_t rows = right ? b * blocks : a * blocks, cols = right ? a * blocks : b * blocks;
    const std::vector<double> m = M.data();
    std::vector<double> out(static_cast<std::size_t>(rows * cols), 0.0);
    for (int64_t k = 0; k < blocks; ++k) {
        for (int64_t i = 0; i < a; ++i) {
            for (int64_t j = 0; j < b; ++j) {
                const int64_t row = right ? j * blocks + k : k * a + i;
                const int64_t col = right ? i * blocks + k : k * b + j;
                out[static_cast<std::size_t>(row * cols + col)] =
                    m[static_cast<std::size_t>(i * b + j)];
            }
        }
    }
    return Tensor::like(like, out, {rows, cols});
}

/// The matrices as a set of their row-major entries.
std::set<std::vector<double>> aux_set(const lean::MatrixVertices &L) {
    std::set<std::vector<double>> out;
    for (const lean::Tensor &V : L.V) {
        out.insert(V.gather().data());
    }
    return out;
}

/// The vertex matrices of A as a set of their row-major entries.
std::set<std::vector<double>> aux_set(const Polytope &A) {
    const Tensor W = A.vertex_matrices();
    const std::vector<double> x = W.data();
    const std::size_t size = static_cast<std::size_t>(W.size(-1) * W.size(-2));
    std::set<std::vector<double>> out;
    for (std::size_t k = 0; k < x.size(); k += size) {
        out.insert({x.begin() + std::ptrdiff_t(k), x.begin() + std::ptrdiff_t(k + size)});
    }
    return out;
}

/// Sums, boxes and numeric factors.
void aux_vertex_operations() {
    oracle::run("polytope.plus", [](oracle::Random &rnd) {
        const Polytope A = aux_random(rnd, 3, 2, 3), B = aux_random(rnd, 4, 2, 3);
        oracle::check(A.plus(B).stacked().V(),
                      lean::Polytope(A.stacked()).plus(B.stacked()).nominal().V());
    });
    oracle::run("polytope.interval", [](oracle::Random &rnd) {
        const Polytope A = aux_random(rnd, 5, 3, 2);
        const Interval box = lean::Polytope(A.stacked()).interval().gather_box();
        const Interval rebuilt = A.interval_matrix();
        oracle::check(rebuilt, lean::Interval::interval_matrix(aux_unstack(box.center(), 3),
                                                               aux_unstack(box.half_width(), 3)));
    });
    oracle::run("polytope.mtimes", [](oracle::Random &rnd) {
        const Polytope A = aux_random(rnd, 4, 3, 2);
        const Tensor M = rnd.matrix(2, 3), N = rnd.matrix(2, 4);
        oracle::check(
            A.linear_map(M).stacked().V(),
            lean::Polytope(A.stacked()).linear_map(aux_block(M, 2, false, A.V())).nominal().V());
        oracle::check(
            A.matmul_right(N).stacked().V(),
            lean::Polytope(A.stacked()).linear_map(aux_block(N, 3, true, A.V())).nominal().V());
    });
}

/// The corner matrices of the other matrix sets.
void aux_corners() {
    oracle::run("matZonotope.vertices", [](oracle::Random &rnd) {
        const Zonotope Z =
            Zonotope::matrix(rnd.matrix(2, 3),
                             Tensor::stack({rnd.matrix(2, 3), rnd.matrix(2, 3), rnd.matrix(2, 3)}));
        test::check(aux_set(Z.mat_polytope()) == aux_set(lean::MatZonotope(Z).vertices()),
                    "matZonotope.matPolytope: the matrices of the oracle");
    });
    oracle::run("intervalMatrix.vertices", [](oracle::Random &rnd) {
        const Interval A = rnd.box_matrix(2, 3);
        const lean::IntervalMatrix L{lean::Interval(A)};
        test::check(aux_set(A.mat_polytope()) == aux_set(L.vertices()),
                    "intervalMatrix.matPolytope: the matrices of the oracle");
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    aux_vertex_operations();
    aux_corners();
    return test::finish("lean matrix polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
