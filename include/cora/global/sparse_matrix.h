// sparse_matrix - a sparse matrix of doubles on the host (compressed rows), for A x products
//
//           A(r, c) = the sum of v[k] over the entries k with i[k] = r and j[k] = c
//
// The state matrix of a large system (a discretized partial differential equation, as heat3d) has a
// few entries per row; the Krylov subspace of LinearSys::reach needs only its products with
// vectors. The coordinates are sorted by row, then column; repeated coordinates are summed in their
// given order, as MATLAB's sparse does, but a sum of zero stays stored. From a dense matrix, the
// entries that are not 0 are kept. A size below 0, coordinates and values of different lengths or a
// coordinate outside the size raises Error::wrong_input_in_constructor; a dense matrix with other
// than two axes raises Error::dimension_mismatch.
//
// Syntax:
//           SparseMatrix A(rows, cols, i, j, v);
//           SparseMatrix A = SparseMatrix::from_dense(M);
//
// Inputs:
//           rows - the number of rows, nonnegative
//           cols - the number of columns, nonnegative
//           i - the row of each entry, 0-based, at least 0 and below rows
//           j - the column of each entry, 0-based, at least 0 and below cols; as many as i
//           v - the value of each entry; as many as i
//           M - the dense matrix (rows, cols), a single one (no batch), read on the host
//
// Outputs:
//           A - the sparse matrix
//
// See also: LinearSys, benchmark_data.h

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   ---
// Reviewed:      01-December-2026 (Tobias Ladner)

// CORA.cpp: coracpp/global/sparse_matrix

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <vector>

namespace cora {

/// A sparse matrix of doubles on the host, stored by compressed rows.
class SparseMatrix {
  public:
    /// The matrix (rows, cols) with the entries v[k] at (i[k], j[k]), 0-based; repeated
    /// coordinates are summed in their order, as MATLAB's sparse.
    SparseMatrix(int64_t rows, int64_t cols, const std::vector<int64_t> &i,
                 const std::vector<int64_t> &j, const std::vector<double> &v);

    /// The nonzero entries of the single matrix M (rows, cols), read on the host.
    static SparseMatrix from_dense(const Tensor &M);

    /// The number of rows.
    int64_t rows() const noexcept { return rows_; }

    /// The number of columns.
    int64_t cols() const noexcept { return cols_; }
    /// The number of stored entries.
    int64_t nnz() const noexcept { return int64_t(values_.size()); }

    /// y = M x for host vectors x (cols) and y (rows); y must not overlap x.
    void matvec(const double *x, double *y) const;

    /// y = M x with every product rounded and each row summed from its last entry, nested to the
    /// right from 0 (no fused multiply-add): the order of the float Arnoldi iteration.
    void matvec_down(const double *x, double *y) const;

    /// The largest Gershgorin bound M_ii + (sum_{j != i} |M_ij| + |M_ji|) / 2 of the quadratic form
    /// of the square matrix, summed from the last column and maximized from the last row.
    double quad_bound_up() const;

    /// The compressed rows: row r holds the entries row_start()[r] .. row_start()[r + 1] - 1 of
    /// columns() and values(), the columns ascending.
    const std::vector<int64_t> &row_start() const noexcept { return row_start_; }

    /// The column index of each stored value.
    const std::vector<int64_t> &columns() const noexcept { return columns_; }

    /// The stored values.
    const std::vector<double> &values() const noexcept { return values_; }

    /// The transpose M'.
    SparseMatrix transpose() const;

    /// [M u; 0 0] for the square M and the column u (rows entries): the state and a constant input
    /// as one state.
    SparseMatrix augment_column(const std::vector<double> &u) const;

    /// The dense matrix (rows, cols), float64 on the current backend and its default device.
    Tensor dense() const;

    /// The dense matrix, with the type and device of the given tensor.
    Tensor dense_like(const Tensor &like) const;

  private:
    int64_t rows_ = 0, cols_ = 0;
    std::vector<int64_t> row_start_; ///< rows + 1 offsets into columns_ and values_
    std::vector<int64_t> columns_;   ///< the column of each entry, ascending within a row
    std::vector<double> values_;

    std::vector<double> host_dense() const; ///< row-major (rows, cols)
};

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
