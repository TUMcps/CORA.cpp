// test_lean_sparse_matrix - SparseMatrix against CORALean's sparse matrix, bit for bit
//
// The compressed rows built from unsorted coordinates (equal coordinates summed in the order given,
// a sum of zero stays stored), the dense matrix, the products `matvec` (summed from the first
// entry) and `matvec_down` (from the last), the transpose, the matrix with a column appended and
// the bound `quad_bound_up` of the quadratic form are CORALean's `sparseMatrixFloat`,
// `matvecFloat`, `matvecDownFloat`, `transposeFloat`, `augmentColumnFloat` and `quadBoundUpFloat`
// at dtype nearest. The matrices are random of 1 to 12 rows with repeated coordinates, entries that
// cancel, empty rows and columns, and a zero in the appended column; a result is the oracle's up to
// the sign of a zero (the wire has none).

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/global/sparse_matrix

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/sparse_matrix.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora;
using test::oracle::check;
using test::oracle::Random;
using test::oracle::without_negative_zero;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The compressed rows of the matrix against the oracle's.
void aux_same(const SparseMatrix &A, const lean::CompressedRows &theirs) {
    test::check(A.row_start() == theirs.row_start, "sparse_matrix: the row starts");
    test::check(A.columns() == theirs.columns, "sparse_matrix: the columns");
    check(without_negative_zero(A.values()), without_negative_zero(theirs.values));
}

/// A random matrix of the given size, its coordinates unsorted with repeats, against the oracle.
void aux_agree(Random &rnd, int64_t rows, int64_t cols, int64_t entries) {
    // 1. the coordinates and values, some of them repeated and one cancelled
    std::vector<int64_t> i, j;
    std::vector<double> v;
    for (int64_t k = 0; k < entries; ++k) {
        i.push_back(int64_t(rnd.uniform(0, double(rows) - 1e-9)));
        j.push_back(int64_t(rnd.uniform(0, double(cols) - 1e-9)));
        v.push_back(rnd.scalar());
        if (k % 4 == 3) {
            i.push_back(i.back());
            j.push_back(j.back());
            v.push_back(k % 8 == 3 ? -v.back() : rnd.scalar());
        }
    }
    std::vector<double> x, u;
    for (int64_t c = 0; c < cols; ++c) {
        x.push_back(rnd.scalar());
    }
    for (int64_t r = 0; r < rows; ++r) {
        u.push_back(r % 3 == 1 ? 0.0 : rnd.scalar());
    }
    // 2. the matrix of CORA.cpp and the oracle's answers
    const SparseMatrix A(rows, cols, i, j, v);
    const lean::SparseMatrixAnswer theirs = lean::sparse_matrix_ops(rows, cols, i, j, v, x, u);
    aux_same(A, theirs.matrix);
    aux_same(A.transpose(), theirs.transpose);
    check(without_negative_zero(A.dense().data()), without_negative_zero(theirs.dense));
    // 3. the products
    std::vector<double> y(std::size_t(rows), 0.0);
    std::vector<double> z(std::size_t(rows), 0.0);
    A.matvec(x.data(), y.data());
    A.matvec_down(x.data(), z.data());
    check(without_negative_zero(y), without_negative_zero(theirs.matvec));
    check(without_negative_zero(z), without_negative_zero(theirs.matvec_down));
    // 4. a square matrix: the appended column and the bound
    if (rows == cols) {
        aux_same(A.augment_column(u), *theirs.augmented);
        check(without_negative_zero({A.quad_bound_up()}),
              without_negative_zero({*theirs.quad_bound_up}));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("sparseMatrix.ops", [](Random &rnd) {
        // 1. square matrices of 1 to 12 rows
        for (const int64_t n : {1, 2, 3, 5, 8, 12}) {
            aux_agree(rnd, n, n, 2 * n);
            aux_agree(rnd, n, n, 4 * n);
        }
        // 2. not square, and sparse enough for empty rows and columns
        aux_agree(rnd, 4, 7, 6);
        aux_agree(rnd, 9, 3, 5);
        aux_agree(rnd, 6, 6, 3);
    });
    // from a dense matrix with a negative entry: every nonzero is kept
    test::oracle::run("sparseMatrix.ops", [](Random &) {
        const SparseMatrix A = SparseMatrix::from_dense(Tensor({{-1.0, 0.0}, {0.0, 2.0}}));
        const lean::SparseMatrixAnswer theirs = lean::sparse_matrix_ops(
            2, 2, {0, 1}, {0, 1}, {-1.0, 2.0}, {1.0, 1.0}, {1.0, 1.0});
        aux_same(A, theirs.matrix);
        test::check(A.nnz() == 2, "sparse_matrix: the number of entries");
    });
    return test::finish("lean sparse_matrix");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
