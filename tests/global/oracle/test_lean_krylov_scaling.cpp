// test_lean_krylov_scaling - the exponents of the states S^-1 x of the Krylov algorithms against
//
// CORALean
//
// priv_krylov_scale against linearSys.balanceScale (Krylov.balanceScaleFloat), exponent by
// exponent: systems in random units, systems that gain nothing by a scaling (a short horizon, a
// balanced matrix, a gain below 4) and data with an entry that no scaling keeps exact. The
// exponents only steer: every diagonal scaling is sound (LinearSys.IsTrajectory.diagScaling).

// Authors:       Claude Sonnet 5.6
// Written:       25-December-2026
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
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using cora::Tensor;
using namespace cora::dynamics;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;

/// The exponents of CORA.cpp against the oracle's for the same data; whether there are any.
bool aux_compare(const std::string &what, const Tensor &A, const std::vector<Vec> &starts,
                 const Tensor &C, double horizon) {
    const int64_t n = A.shape()[0];
    HostMatVec M{n, std::make_shared<cora::SparseMatrix>(cora::SparseMatrix::from_dense(A)),
                 std::nullopt};
    std::vector<Vec> vectors = starts;
    KrylovOutputs rows = priv_krylov_outputs(C, n);
    const std::vector<int> mine = priv_krylov_scale(M, vectors, rows, horizon);
    Vec flat;
    for (const Vec &v : starts) {
        flat.insert(flat.end(), v.begin(), v.end());
    }
    const std::vector<int64_t> theirs = cora::lean::balance_scale(
        A, Tensor::from_data(flat, {int64_t(starts.size()), n}), C, horizon);
    test::check(std::vector<int64_t>(mine.begin(), mine.end()) == theirs, what + ": the exponents");
    return !mine.empty();
}

/// Random systems of n states whose units differ by powers of the base.
void aux_random_systems(cora::Rng &rng) {
    int scaled = 0, kept = 0;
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
        const bool some =
            aux_compare("random " + std::to_string(k), Tensor::from_data(a, {n, n}), {v, w},
                        Tensor::from_data(c, {2, n}), k % 7 == 0 ? 0.01 : 10.0);
        (some ? scaled : kept) += 1;
    }
    test::check(scaled > 0 && kept > 0, "some systems are scaled, some are not");
}

/// Systems that gain nothing, and data that no scaling keeps exact.
void aux_no_gain() {
    const Tensor one = Tensor::from_data({1.0, 1.0}, {1, 2});
    const Tensor oscillator({{0.0, 1.0}, {-1e4, 0.0}});
    aux_compare("an oscillator", oscillator, {{1.0, 0.1}}, one, 10.0);
    aux_compare("a short horizon", oscillator, {{1.0, 0.1}}, one, 1e-4);
    aux_compare("a rotation", Tensor({{0.0, 1.0}, {-1.0, 0.0}}), {{1.0, 2.0}}, one, 100.0);
    aux_compare("a triangular matrix", Tensor({{-1.0, 1e6}, {0.0, -1.0}}), {{1.0, 2.0}}, one, 1e4);
    aux_compare("a small gain", Tensor({{0.0, 4.0}, {-16.0, 0.0}}), {{1.0, 2.0}}, one, 10.0);
    const double odd = 3 * std::numeric_limits<double>::denorm_min(),
                 huge = std::numeric_limits<double>::max();
    aux_compare("a start vector that overflows", oscillator, {{huge, 1.0}}, one, 10.0);
    aux_compare("a subnormal row", oscillator, {{1.0, 1.0}}, Tensor::from_data({odd, 1.0}, {1, 2}),
                10.0);
    aux_compare("a subnormal entry of A",
                Tensor({{0.0, 1.0, 0.0}, {-1e4, 0.0, 0.0}, {odd, 0.0, -1.0}}), {{1.0, 1.0, 1.0}},
                Tensor::eye(3), 10.0);
    // the longest row of C S has no room
    aux_compare("long rows", oscillator, {{1.0, 0.1}}, Tensor::from_data({3.0, 0.0}, {1, 2}), 10.0);
    aux_compare("a row of zeros", oscillator, {{1.0, 0.1}}, Tensor::from_data({0.0, 0.0}, {1, 2}),
                10.0);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linearSys.balanceScale", [](test::oracle::Random &) {
        // the op rounds to nearest, as CORA.cpp does
        const cora::lean::DTypeScope dtype("nearest");
        cora::Rng rng(17);
        aux_random_systems(rng);
        aux_no_gain();
    });
    return test::finish("lean krylov scaling");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
