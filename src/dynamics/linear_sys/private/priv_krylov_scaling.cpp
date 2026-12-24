// priv_krylov_scaling - a linear system in the states S^-1 x for the Krylov algorithms
//
// S balances A: Osborne's sweeps move the scale of a state by the power of two that evens the
// off-diagonal sums of its row and column, on the stored entries only. A state without either sum
// keeps its scale (in a triangular A the balance has no end). One common factor then makes S as
// large as it can be while no row of C S has a larger norm than that of C, so that krylov_error
// still bounds what a window adds to an output.
//
// Syntax:
//           std::vector<int> e = priv_krylov_scale(A, vectors, C, horizon);
//
// Inputs:
//           A - the products with the state matrix
//           vectors - the start vectors
//           C - the rows that meet the trajectories
//           horizon - the time the vectors are followed for
//
// Outputs:
//           e - the exponents of S (empty: nothing changed)
//
// See also: krylov.cpp, priv_krylov_reach.h, priv_krylov_windows.cpp
//
// References:
//    [1] E. E. Osborne. "On pre-conditioning of matrices", Journal of the ACM 7(4), 1960,
//        pp. 338-345.

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA runs the Krylov algorithms in the given states
// CORA.cpp: coracpp/linearSys/krylov_scaling
// CORALean: ContDynamics/LinearSys/Theorems/IsTrajectoryDiagScaling.lean
// CORALean: ContDynamics/LinearSys/Theorems/InputReachDiagScaling.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_krylov_scaling.h"
#include "cora/global/sparse_matrix.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_krylov_reach.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
using Vec = std::vector<double>;

/// Tuning: the most sweeps of the balance, and the largest exponent of a scale.
constexpr int kSweeps = 20, kMaxExponent = 100;

/// Tuning: a trajectory whose error can grow by less than e over the horizon is not scaled, nor
/// one whose growth rate falls by less than the gain.
constexpr double kMinGrowth = 1.0, kMinGain = 4.0;


// The scales --------------------------------------------------------------------------------------

/// The sum of |M_ij| s_j over the stored entries j != i of row i.
double aux_row_sum(const SparseMatrix &M, const Vec &s, int64_t i) {
    double sum = 0.0;
    for (int64_t k = M.row_start()[size_t(i)]; k < M.row_start()[size_t(i + 1)]; ++k) {
        const int64_t j = M.columns()[size_t(k)];
        sum += j == i ? 0.0 : std::abs(M.values()[size_t(k)]) * s[size_t(j)];
    }
    return sum;
}

/// The exponents that balance A: until a sweep changes none.
std::vector<int> aux_balance(const SparseMatrix &A) {
    const SparseMatrix At = A.transpose();
    std::vector<int> e(size_t(A.rows()), 0);
    // the scales 2^e and 2^-e
    Vec s(e.size(), 1.0), inverse(e.size(), 1.0);
    bool moved = true;
    for (int sweep = 0; moved && sweep < kSweeps; ++sweep) {
        moved = false;
        for (int64_t i = 0; i < A.rows(); ++i) {
            const auto at = size_t(i);
            const double row = aux_row_sum(A, s, i) * inverse[at];
            const double column = aux_row_sum(At, inverse, i) * s[at];
            // a sum of zero, NaN or an overflow: the scale stays
            const double ratio = row / column;
            if (!(ratio > 0.0 && std::isfinite(ratio))) {
                continue;
            }
            const int step = std::ilogb(ratio) / 2;
            if (step != 0 && std::abs(e[at] + step) <= kMaxExponent) {
                e[at] += step;
                s[at] = std::scalbn(1.0, e[at]);
                inverse[at] = std::scalbn(1.0, -e[at]);
                moved = true;
            }
        }
    }
    return e;
}

/// The length of row r of C S relative to that of C; NaN for a row of zeros or an overflow.
double aux_relative_length(const KrylovOutputs &C, const std::vector<int> &e, int64_t r) {
    double before = 0.0, after = 0.0;
    for (int64_t k = C.row_ptr[size_t(r)]; k < C.row_ptr[size_t(r + 1)]; ++k) {
        const double x = C.val[size_t(k)], y = std::scalbn(x, e[size_t(C.col[size_t(k)])]);
        before += x * x;
        after += y * y;
    }
    return std::sqrt(after / before);
}

/// Adds to every exponent the largest number for which no row of C S is longer than that of C.
void aux_common_factor(std::vector<int> &e, const KrylovOutputs &C) {
    // the largest scale is 1: every row gets shorter or stays
    const int largest = *std::max_element(e.begin(), e.end());
    for (int &x : e) {
        x -= largest;
    }
    double longest = 0.0;
    for (int64_t r = 0; r < C.o; ++r) {
        const double length = aux_relative_length(C, e, r);
        longest = length > longest ? length : longest;
    }
    // the room to the length 1, as a power of two
    const int room = longest > 0.0 && longest <= 1.0 ? std::ilogb(1.0 / longest) : 0;
    for (int &x : e) {
        x += room;
    }
}


// The scaled data ---------------------------------------------------------------------------------

/// x becomes x 2^e; false if that is not exact: scaled back it must be x again, bit for bit.
bool aux_scale(double &x, int e) {
    const double y = std::scalbn(x, e);
    const bool exact = std::isfinite(y) && std::scalbn(y, -e) == x;
    x = y;
    return exact;
}

/// The vectors S^-1 v; none if an entry is not exact.
std::optional<std::vector<Vec>> aux_vectors(std::vector<Vec> vectors, const std::vector<int> &e) {
    for (Vec &v : vectors) {
        for (size_t i = 0; i < v.size(); ++i) {
            if (!aux_scale(v[i], -e[i])) {
                return std::nullopt;
            }
        }
    }
    return vectors;
}

/// The matrix S^-1 A S; none if an entry is not exact.
std::optional<HostMatVec> aux_matrix(const SparseMatrix &A, const std::vector<int> &e) {
    std::vector<int64_t> rows;
    rows.reserve(A.values().size());
    Vec values = A.values();
    for (int64_t i = 0; i < A.rows(); ++i) {
        for (int64_t k = A.row_start()[size_t(i)]; k < A.row_start()[size_t(i + 1)]; ++k) {
            rows.push_back(i);
            if (!aux_scale(values[size_t(k)], e[size_t(A.columns()[size_t(k)])] - e[size_t(i)])) {
                return std::nullopt;
            }
        }
    }
    return HostMatVec{A.rows(),
                      std::make_shared<SparseMatrix>(A.rows(), A.cols(), rows, A.columns(), values),
                      std::nullopt};
}

/// The rows C S with their norms; none if an entry is not exact.
std::optional<KrylovOutputs> aux_outputs(KrylovOutputs C, const std::vector<int> &e) {
    for (size_t k = 0; k < C.val.size(); ++k) {
        if (!aux_scale(C.val[k], e[size_t(C.col[k])])) {
            return std::nullopt;
        }
    }
    C.rows = priv_krylov_row_norms(C);
    return C;
}

/// The positive part of the bound of the quadratic form, the growth rate of the error bounds.
double aux_growth_rate(const HostMatVec &A) { return std::max(0.0, A.quad_bound()); }

/// The exponents of S; empty where the error grows by less than e over the horizon, or where the
/// balance leaves the states as they are.
std::vector<int> aux_scales(const HostMatVec &A, const KrylovOutputs &C, double horizon) {
    if (!(aux_growth_rate(A) * horizon > kMinGrowth)) {
        return {};
    }
    std::vector<int> e = aux_balance(*A.M);
    if (std::all_of(e.begin(), e.end(), [&](int x) { return x == e[0]; })) {
        return {};
    }
    aux_common_factor(e, C);
    return e;
}

/// The data in the states S^-1 x.
struct Scaled {
    HostMatVec A;
    std::vector<Vec> vectors;
    KrylovOutputs C;
};

/// The scaled data; none without scales, if one entry is not exact, or if the growth rate of the
/// error does not fall by the least gain.
std::optional<Scaled> aux_scaled(const HostMatVec &A, const std::vector<Vec> &vectors,
                                 const KrylovOutputs &C, const std::vector<int> &e) {
    if (e.empty()) {
        return std::nullopt;
    }
    std::optional<HostMatVec> matrix = aux_matrix(*A.M, e);
    if (!matrix || !(aux_growth_rate(*matrix) * kMinGain <= aux_growth_rate(A))) {
        return std::nullopt;
    }
    std::optional<KrylovOutputs> rows = aux_outputs(C, e);
    std::optional<std::vector<Vec>> starts = aux_vectors(vectors, e);
    if (!rows || !starts) {
        return std::nullopt;
    }
    return Scaled{std::move(*matrix), std::move(*starts), std::move(*rows)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<int> priv_krylov_scale(HostMatVec &A, std::vector<Vec> &vectors, KrylovOutputs &C,
                                   double horizon) {
    // 1. the exponents of S, none where scales are no gain
    std::vector<int> e = aux_scales(A, C, horizon);
    // 2. the scaled data, none if an entry is not exact or the growth rate is no gain
    std::optional<Scaled> scaled = aux_scaled(A, vectors, C, e);
    // 3. without it S = I
    if (!scaled) {
        return {};
    }
    // 4. all of it is exact: the data moves to the states S^-1 x
    A = std::move(scaled->A);
    vectors = std::move(scaled->vectors);
    C = std::move(scaled->C);
    // 5. the exponents of S
    return e;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
