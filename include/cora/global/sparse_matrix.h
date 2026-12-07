// sparse_matrix - a sparse matrix of doubles on the host (compressed rows), for A x products
//
// The state matrix of a large system (a discretized partial differential equation, as heat3d)
// has a few entries per row; the Krylov subspace of LinearSys::reach needs only its products with
// vectors. Built from coordinates (MATLAB's sparse(i, j, v), 0-based; repeated entries are
// summed), or from a dense matrix.
//
// Syntax:
//           SparseMatrix A(rows, cols, i, j, v);
//           A.matvec(x, y);
//           Tensor D = A.dense();
//
// Operations:
//           matvec, matvec_down, quad_bound_up, transpose, dense (sparse_matrix.cpp)
//
// See also: LinearSys, benchmark_data.h

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   ---
// Reviewed:      01-December-2026 (Tobias Ladner)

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

    /// y = M x with every product rounded and each row summed from its last entry, as CORALean's
    /// `dotUp` at `nearest`: the order of the float Arnoldi iteration (no fused multiply-add).
    void matvec_down(const double *x, double *y) const;

    /// CORALean's `Krylov.quadBoundUp` of the square matrix: the largest Gershgorin bound
    /// `M_ii + (sum_{j != i} |M_ij| + |M_ji|) / 2` of the quadratic form, in CORALean's order.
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

    /// [M u; 0 0] for the square M and the column u (rows entries): CORA's integrator matrix.
    SparseMatrix augment_column(const std::vector<double> &u) const;

    /// The dense matrix (rows, cols) like `like` (its backend, device and dtype), else float64 on
    /// the default backend.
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
