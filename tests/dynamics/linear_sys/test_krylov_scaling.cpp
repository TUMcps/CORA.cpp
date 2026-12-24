// test_krylov_scaling - the states S^-1 x of the Krylov algorithms
//
// S holds powers of two and all data moves exactly or not at all: the scaled matrix, vectors and
// rows are s_j A_ij / s_i, v_i / s_i and C_ri s_i to the last bit, and one entry that would lose
// bits or overflow leaves everything as it was. S = I for balanced matrices, short horizons and
// matrices whose balance has no end (triangular ones). No row of C S is longer than that of C.

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: no counterpart in CORA v2026.1.0 (see priv_krylov_scaling.h)
// PROPERTY: coracpp/linearSys/krylov_scaling

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_krylov_reach.h"
#include "dynamics/linear_sys/private/priv_krylov_scaling.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
using Vec = std::vector<double>;

/// The data of a run, and its scaling over the horizon.
struct Data {
    int64_t n;
    HostMatVec A;
    std::vector<Vec> vectors;
    KrylovOutputs C;

    Data(const Tensor &matrix, std::vector<Vec> starts, const std::optional<Tensor> &rows)
        : n(matrix.shape()[0]),
          A{n, std::make_shared<SparseMatrix>(SparseMatrix::from_dense(matrix)), std::nullopt},
          vectors(std::move(starts)), C(priv_krylov_outputs(rows, n)) {}

    std::vector<int> scale(double horizon = 10.0) {
        return priv_krylov_scale(A, vectors, C, horizon);
    }
};

/// The data did not move: the same matrix, vectors and rows.
bool unchanged(const Data &a, const Data &b) {
    return a.A.M->values() == b.A.M->values() && a.vectors == b.vectors && a.C.val == b.C.val &&
           a.C.rows == b.C.rows;
}

/// The given data in the states S^-1 x, entry by entry.
void moved_exactly(const std::string &what, const Data &given, const Data &got,
                   const std::vector<int> &e) {
    check(int64_t(e.size()) == given.n, what + ": scaled");
    if (int64_t(e.size()) != given.n) {
        return;
    }
    const auto s = [&](int64_t i) { return std::scalbn(1.0, e[std::size_t(i)]); };
    const Vec a = given.A.M->dense().data(), b = got.A.M->dense().data();
    bool same = true;
    for (int64_t i = 0; i < given.n; ++i) {
        for (int64_t j = 0; j < given.n; ++j) {
            const auto at = std::size_t(i * given.n + j);
            same = same && b[at] == a[at] * (s(j) / s(i));
        }
        for (std::size_t v = 0; v < given.vectors.size(); ++v) {
            same =
                same && got.vectors[v][std::size_t(i)] == given.vectors[v][std::size_t(i)] / s(i);
        }
    }
    for (std::size_t k = 0; k < given.C.val.size(); ++k) {
        same = same && got.C.val[k] == given.C.val[k] * s(given.C.col[k]);
    }
    check(same, what + ": the scaled data");
    // the rows of C S against those of C, and whether one of them has more room
    bool shorter = true, full = false;
    for (std::size_t r = 0; r < given.C.rows.size(); ++r) {
        shorter = shorter && got.C.rows[r] <= given.C.rows[r] * (1 + 1e-15);
        full = full || 2 * got.C.rows[r] > given.C.rows[r] * (1 - 1e-15);
    }
    check(shorter && full, what + ": the rows of C S are as long as they can be");
}

/// x'' = -1e4 x and random systems in random units.
void unbalanced_systems_are_scaled() {
    const Data osc(Tensor({{0.0, 1.0}, {-1e4, 0.0}}), {{1.0, 0.1}, {0.0, 0.0}}, std::nullopt);
    Data scaled = osc;
    moved_exactly("x'' = -1e4 x", osc, scaled, scaled.scale());
    check(scaled.A.quad_bound() <= 200, "x'' = -1e4 x: the growth rate");
    cora::Rng rng(17);
    for (int k = 0; k < 20; ++k) {
        const int n = 6;
        Vec a(n * n), v(n), c(2 * n);
        rng.uniform(a.data(), n * n, -1.0, 1.0);
        rng.uniform(v.data(), n, -1.0, 1.0);
        rng.uniform(c.data(), 2 * n, -1.0, 1.0);
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < n; ++j) {
                a[std::size_t(i * n + j)] *= std::pow(7.3, double(i - j));
            }
        }
        const Data given(Tensor::from_data(a, {n, n}), {v}, Tensor::from_data(c, {2, n}));
        Data got = given;
        moved_exactly("random " + std::to_string(k), given, got, got.scale());
    }
}

/// S = I where it gains nothing, and the data is as it was.
void balanced_systems_are_not() {
    for (const auto &[what, A, horizon] :
         {std::tuple{"a rotation", Tensor({{0.0, 1.0}, {-1.0, 0.0}}), 100.0},
          std::tuple{"a symmetric matrix", Tensor({{-1e4, 3e3}, {3e3, 5.0}}), 100.0},
          std::tuple{"a double integrator", Tensor({{0.0, 1.0}, {0.0, 0.0}}), 1e4},
          std::tuple{"a triangular matrix", Tensor({{-1.0, 1e6}, {0.0, -1.0}}), 1e4},
          std::tuple{"a decay", Tensor({{-1e4, 1.0}, {1e3, -1e4}}), 100.0},
          std::tuple{"a short horizon", Tensor({{0.0, 1.0}, {-1e4, 0.0}}), 1e-4},
          std::tuple{"NaN", Tensor({{0.0, 1.0}, {std::nan(""), 0.0}}), 1.0}}) {
        const Data given(A, {{1.0, 2.0}}, std::nullopt);
        Data got = given;
        check(got.scale(horizon).empty() && got.A.M == given.A.M && got.vectors == given.vectors &&
                  got.C.val == given.C.val,
              std::string(what) + ": S = I");
    }
}

/// An entry that would lose bits or overflow: nothing moves.
void inexact_entries_leave_the_data() {
    const Tensor A({{0.0, 1.0}, {-1e4, 0.0}});
    const double odd = 3 * std::numeric_limits<double>::denorm_min(),
                 huge = std::numeric_limits<double>::max();
    // S = diag(2^-6, 1) or close to it: x / s_1 can overflow, C_1 s_1 can lose bits
    for (const auto &[what, start, row] :
         {std::tuple{"a start vector that overflows", Vec{huge, 1.0}, Vec{1.0, 1.0}},
          std::tuple{"an infinite start vector", Vec{INFINITY, 1.0}, Vec{1.0, 1.0}},
          std::tuple{"a subnormal row", Vec{1.0, 1.0}, Vec{odd, 1.0}}}) {
        const Data given(A, {{1.0, 1.0}, start}, Tensor::from_data(row, {1, 2}));
        Data got = given;
        check(got.scale().empty() && unchanged(given, got), std::string(what) + ": S = I");
    }
    // a subnormal entry of A beside the large ones
    const Data given(Tensor({{0.0, 1.0, 0.0}, {-1e4, 0.0, 0.0}, {odd, 0.0, -1.0}}),
                     {{1.0, 1.0, 1.0}}, std::nullopt);
    Data got = given;
    check(got.scale().empty() && unchanged(given, got), "a subnormal entry of A: S = I");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    unbalanced_systems_are_scaled();
    balanced_systems_are_not();
    inexact_entries_leave_the_data();
    return test::finish("krylov scaling");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
