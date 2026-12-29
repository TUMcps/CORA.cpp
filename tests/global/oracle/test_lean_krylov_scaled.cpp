// test_lean_krylov_scaled - the data in the states S^-1 x of the Krylov algorithms against CORALean
//
// Where priv_krylov_scale moves a system, its matrix, start vectors and rows are the ones of
// linearSys.scaledSystem (Krylov.scaledSystemFloat) at the same exponents, entry by entry, and the
// run of the oracle says that they are exact: then they are S^-1 A S, S^-1 v and C S without
// rounding and C' e^{tA'} v' = C e^{tA} v (Krylov.scaledSystemFloat_exact).

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/linearSys/krylov_scaling

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/krylov.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/rng.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_krylov_reach.h"
#include "dynamics/linear_sys/private/priv_krylov_scaling.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using cora::Tensor;
using namespace cora::dynamics;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;

/// The stored entries of a row-compressed matrix as a dense one.
Vec aux_dense(const std::vector<int64_t> &start, const std::vector<int64_t> &columns,
              const Vec &values, int64_t rows, int64_t n) {
    Vec out(std::size_t(rows * n), 0.0);
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t k = start[std::size_t(i)]; k < start[std::size_t(i + 1)]; ++k) {
            out[std::size_t(i * n + columns[std::size_t(k)])] = values[std::size_t(k)];
        }
    }
    return out;
}

/// The data of CORA.cpp in the states S^-1 x against the oracle's; whether there is a scaling.
bool aux_compare(const std::string &what, const Tensor &A, const std::vector<Vec> &starts,
                 const Tensor &C, double horizon) {
    // the sparse form of A that the Krylov projection takes
    const int64_t n = A.shape()[0];
    HostMatVec M{n, std::make_shared<cora::SparseMatrix>(cora::SparseMatrix::from_dense(A)),
                 std::nullopt};
    std::vector<Vec> vectors = starts;
    KrylovOutputs rows = priv_krylov_outputs(C, n);
    const std::vector<int> e = priv_krylov_scale(M, vectors, rows, horizon);
    if (e.empty()) {
        return false;
    }
    Vec flat, mine;
    for (std::size_t v = 0; v < starts.size(); ++v) {
        flat.insert(flat.end(), starts[v].begin(), starts[v].end());
        mine.insert(mine.end(), vectors[v].begin(), vectors[v].end());
    }
    // the same scaling by the oracle, on CORA.cpp's exponents
    const auto theirs =
        cora::lean::scaled_system(A, Tensor::from_data(flat, {int64_t(starts.size()), n}), C,
                                  std::vector<int64_t>(e.begin(), e.end()));
    test::check(theirs.has_value(), what + ": exact");
    if (!theirs) {
        return true;
    }
    test::check(aux_dense(M.M->row_start(), M.M->columns(), M.M->values(), n, n) ==
                    theirs->A.data(),
                what + ": the matrix");
    test::check(mine == theirs->vectors.data(), what + ": the start vectors");
    test::check(aux_dense(rows.row_ptr, rows.col, rows.val, rows.o, n) == theirs->C.data(),
                what + ": the rows");
    return true;
}

/// Random systems of n states whose units differ by powers of the base.
void aux_random_systems(cora::Rng &rng) {
    int scaled = 0;
    for (int k = 0; k < 40; ++k) {
        const int n = 2 + k % 5;
        const double base = k % 4 == 0 ? 1.3 : 7.3;
        const auto size = std::size_t(n);
        Vec a(size * size), v(size), w(size), c(2 * size);
        rng.uniform(a.data(), n * n, -1.0, 1.0);
        rng.uniform(v.data(), n, -1.0, 1.0);
        rng.uniform(w.data(), n, -1.0, 1.0);
        rng.uniform(c.data(), 2 * n, -1.0, 1.0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                a[std::size_t(i) * size + std::size_t(j)] *= std::pow(base, i - j);
            }
        }
        // some entries of A vanish
        a[std::size_t(k) % (size * size)] = 0.0;
        scaled += aux_compare("random " + std::to_string(k), Tensor::from_data(a, {n, n}), {v, w},
                              Tensor::from_data(c, {2, n}), 10.0)
                      ? 1
                      : 0;
    }
    test::check(scaled > 0, "some systems are scaled");
}

/// An exponent that no entry survives: the oracle says so.
void aux_not_exact() {
    const double third = 1.0 / 3.0;
    const auto r = cora::lean::scaled_system(Tensor({{0.0, third}, {-third, 0.0}}),
                                             Tensor::from_data({third, 1e-20 / 3}, {1, 2}),
                                             Tensor::from_data({third, third}, {1, 2}), {0, 1000});
    test::check(!r.has_value(), "an underflow is not exact");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linearSys.scaledSystem", [](test::oracle::Random &) {
        const cora::lean::DTypeScope dtype("nearest");
        cora::Rng rng(17);
        aux_random_systems(rng);
        // the rows of an oscillator with a long one, scaled by a common factor
        aux_compare("long rows", Tensor({{0.0, 1.0}, {-1e4, 0.0}}), {{1.0, 0.1}},
                    Tensor::from_data({3.0, 0.0}, {1, 2}), 10.0);
        aux_not_exact();
    });
    return test::finish("lean krylov scaled");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
