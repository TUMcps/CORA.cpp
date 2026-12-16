// test_sparse_matrix_property - the sparse matrix of doubles against the dense one
//
// On seeded random matrices (with repeated coordinates, empty rows and columns): the dense form is
// the sum of the entries at each coordinate, both products M x are the dense product up to the
// rounding of their sums, the transpose is an involution that maps the dense matrix to its
// transpose, the column augmentation is [M u; 0 0], and the Gershgorin bound of the quadratic form
// is at least x' M x for every sampled x (the bound of a nonexpansive matrix is at most 0).

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/global/sparse_matrix

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random sparse matrix of the given size with about a quarter of the entries, some coordinates
/// repeated; its dense form as the sum of the entries.
struct Draw {
    SparseMatrix M;
    std::vector<double> dense;
};

Draw random_matrix(Rng &rng, int64_t rows, int64_t cols) {
    std::vector<int64_t> i, j;
    std::vector<double> v, dense(size_t(rows * cols), 0.0);
    for (int64_t k = 0; k < rows * cols / 4 + 1; ++k) {
        const auto r = static_cast<int64_t>(rng.uniform(0.0, double(rows) - 1e-9));
        const auto c = static_cast<int64_t>(rng.uniform(0.0, double(cols) - 1e-9));
        const double x = rng.uniform(-2.0, 2.0);
        i.push_back(r);
        j.push_back(c);
        v.push_back(x);
        dense[size_t(r * cols + c)] += x;
        if (k % 5 == 0) { // the same coordinate again
            i.push_back(r);
            j.push_back(c);
            v.push_back(0.5);
            dense[size_t(r * cols + c)] += 0.5;
        }
    }
    return {SparseMatrix(rows, cols, i, j, v), dense};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(39);
    for (int rep = 0; rep < 12; ++rep) {
        const int64_t rows = 3 + rep, cols = 2 + (rep * 5) % 9;
        const Draw d = random_matrix(rng, rows, cols);
        // the dense form is the sum at every coordinate
        const std::vector<double> got = d.M.dense().data();
        double gap = 0;
        for (size_t e = 0; e < got.size(); ++e) {
            gap = std::max(gap, std::abs(got[e] - d.dense[e]));
        }
        check(gap < 1e-14, "dense: the sum of the entries at each coordinate");
        check(test::close(SparseMatrix::from_dense(d.M.dense()).dense(), d.M.dense(), 0.0),
              "from_dense inverts dense");
        // both products against the dense product and a long double reference
        const std::vector<double> x = rng.uniform(size_t(cols), -1.0, 1.0);
        std::vector<double> y(static_cast<size_t>(rows), 0.0), z(static_cast<size_t>(rows), 0.0);
        d.M.matvec(x.data(), y.data());
        d.M.matvec_down(x.data(), z.data());
        bool products = true;
        for (int64_t r = 0; r < rows; ++r) {
            long double exact = 0, magnitude = 0;
            for (int64_t c = 0; c < cols; ++c) {
                exact += (long double)(d.dense[size_t(r * cols + c)]) * x[size_t(c)];
                magnitude += std::abs((long double)(d.dense[size_t(r * cols + c)]) * x[size_t(c)]);
            }
            const long double tol =
                (long double)(2 * (cols + 2)) * DBL_EPSILON * magnitude + 1e-15L;
            products = products && std::abs((long double)(y[size_t(r)]) - exact) <= tol &&
                       std::abs((long double)(z[size_t(r)]) - exact) <= tol;
        }
        check(products, "matvec and matvec_down are the dense product up to the rounding");
        // the transpose
        const SparseMatrix T = d.M.transpose();
        check(T.rows() == cols && T.cols() == rows && T.nnz() == d.M.nnz(),
              "transpose: the shape and the entries");
        check(test::close(T.dense(), d.M.dense().matrix_transpose(), 0.0),
              "transpose: the dense transpose");
        check(test::close(T.transpose().dense(), d.M.dense(), 0.0), "transpose: an involution");
        // the row starts are monotone and the columns ascend within a row
        bool ordered = d.M.row_start().front() == 0 && d.M.row_start().back() == d.M.nnz();
        for (int64_t r = 0; r < rows; ++r) {
            ordered = ordered && d.M.row_start()[size_t(r)] <= d.M.row_start()[size_t(r + 1)];
            for (int64_t k = d.M.row_start()[size_t(r)] + 1; k < d.M.row_start()[size_t(r + 1)];
                 ++k) {
                ordered = ordered && d.M.columns()[size_t(k - 1)] < d.M.columns()[size_t(k)];
            }
        }
        check(ordered, "compressed rows: monotone starts, ascending columns");
    }
    // the square matrices: the augmentation and the Gershgorin bound of the quadratic form
    for (int rep = 0; rep < 12; ++rep) {
        const int64_t n = 3 + rep;
        const Draw d = random_matrix(rng, n, n);
        // the augmented matrix entry by entry
        const std::vector<double> u = rng.uniform(size_t(n), -1.0, 1.0);
        const std::vector<double> big = d.M.augment_column(u).dense().data();
        bool same = d.M.augment_column(u).rows() == n + 1;
        for (int64_t r = 0; r <= n; ++r) {
            for (int64_t c = 0; c <= n; ++c) {
                const double want = r < n && c < n ? d.dense[size_t(r * n + c)]
                                                   : (r < n && c == n ? u[size_t(r)] : 0.0);
                same = same && std::abs(big[size_t(r * (n + 1) + c)] - want) < 1e-14;
            }
        }
        check(same, "augment_column is [M u; 0 0]");
        // the bound against the Rayleigh quotients of random vectors
        const double bound = d.M.quad_bound_up();
        double worst = -1e300;
        for (int s = 0; s < 40; ++s) {
            const std::vector<double> x = rng.normal(size_t(n), 1.0);
            double q = 0, nn = 0;
            for (int64_t r = 0; r < n; ++r) {
                nn += x[size_t(r)] * x[size_t(r)];
                for (int64_t c = 0; c < n; ++c) {
                    q += x[size_t(r)] * d.dense[size_t(r * n + c)] * x[size_t(c)];
                }
            }
            worst = std::max(worst, q / nn);
        }
        check(worst <= bound + 1e-12, "quad_bound_up holds the Rayleigh quotients: " +
                                          std::to_string(worst) + " <= " + std::to_string(bound));
    }
    return test::finish("sparse_matrix property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
