// priv_verify_ra_support_function - reach-avoid verification of a linear system by supports
//
// Only the distance of the set to each halfspace C_s y <= d_s is computed, by supports along the
// directions l_k = (e^{A dt}')^k (C_s C)'. The step shrinks until every halfspace holds for the
// whole horizon or a trajectory of R0 and the center of U hits one.
//
// Every system runs the certified loop first; its errors carry a growth bound of e^{A t}. Where it
// allows no answer the second loop runs, without a proof, never on lean: e^{mu t_final} (mu the log
// norm) or a distance overflows, or the error alone hides a distance at an unverified time, where
// smaller steps would help only at absurd counts. This rule is tuning, no part of the proof; a pass
// that fails by its curvature only shrinks its step. Departures from the proof, all to "not
// verified": the end of that loop, a distance not finite, a step below 1e-12, a count of steps that
// is no int, a pass above the memory limit kPassBytes (this one in the second loop too).
//
// Syntax:
//           res = priv_verify_ra_support_function(sys, params, specs);
//
// Inputs:
//           sys - linear system
//           params - the options with R0, U and t_final
//           specs - safe and unsafe halfspaces
//
// Outputs:
//           res - whether the specifications are verified (false if undecided at a step below
//                 1e-12, after an overflow or at the memory limit), the iterations, the last step
//                 size and count, the time spent, the falsifying initial state and time
//
// See also: LinearSys::verify
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using reachability
//        analysis with support functions", HSCC 2023.

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_verifyRA_supportFunc.m
// CORALean: ContDynamics/LinearSys/Operations/VerifySupportFuncFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/backend/lean.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/threads.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_correction.h"
#include "dynamics/linear_sys/private/priv_verify_energy.h" // IWYU pragma: keep
#include "dynamics/linear_sys/private/priv_verify_exp_ball.h"
#include "dynamics/linear_sys/private/priv_verify_pass_memory.h"
#include "dynamics/linear_sys/private/priv_verify_time.h"
#include "global/exact_time.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace cora::sets;
using namespace cora::specification;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The center (n, 1) and the generators (n, m) of R0 as columns, as the support-function bounds of
/// the initial set are written; each is taken once per verification.
Tensor aux_center_column(const Zonotope &Z) { return Z.center().expand_dims(-1); }
Tensor aux_generator_columns(const Zonotope &Z) { return Z.generators().matrix_transpose(); }


// Constants and types -----------------------------------------------------------------------------

constexpr int kMaxEta = 75;          // Taylor terms before a step size counts as not converged
constexpr int kStepsStart = 100;     // steps of the first pass
constexpr double kShrinkFixed = 0.2; // step size factor of a pass that does not decide
constexpr double kShrinkNonconverged = 0.2; // factor when a Taylor sum does not converge

constexpr const char *kNotConverged = "the matrices of a step do not converge above the smallest "
                                      "step size";
constexpr const char *kNoBound =
    "the growth bound of the system over the time horizon is too large for the certified loop, "
    "and the lean backend has no other";
constexpr const char *kTooLarge =
    "a pass over the steps it needs would take more than 8 GiB of memory; a shorter time horizon "
    "or fewer specifications at once take less";
constexpr const char *kOverflow = "a distance to a halfspace overflowed";

using Intervals = std::vector<std::array<double, 2>>;

/// A matrix by rows of nonzeros.
struct Csr {
    std::vector<int64_t> row_ptr, col_idx;
    std::vector<double> val;
};

/// A^i / i!, kept over the passes.
struct Expmat {
    std::optional<VerifyPowers> powers;
    std::vector<double> scales; // balanceScalesFloat of A, for the remainders of F and G
    // A by rows (CSR) when it is sparse: the powers then cost n nnz(A) instead of n^3.
    bool sparse_a = false;
    Csr a;
};

/// A matrix by rows, each stored from its first to its last nonzero column.
struct Banded {
    int64_t n = 0;
    std::vector<int64_t> lo, hi, offset; // the columns [lo, hi) of row k start at val[offset[k]]
    std::vector<double> val;
};

/// An interval matrix as its center and radius.
struct IntMat {
    Tensor center, rad;
};

/// The halfspaces Cs y <= ds, row-major (nr, p), after every specification is a safe set, each with
/// the times [t0, t1] at which it is required (without a window, all).
struct SpecRows {
    std::vector<double> Cs, ds;
    Intervals window;
    int nr = 0;
};

/// What a pass propagates: the directions l_k as rows (k * nr + s), their products with R0's
/// generators, and the distances of the affine solution and the curvature enlargement.
struct Pass {
    Tensor LT;
    std::vector<double> ltg, affine_tp, Cbloat;
};


// Linear algebra ----------------------------------------------------------------------------------

/// Whether every value is finite.
bool aux_all_finite(const std::vector<double> &x) {
    return std::all_of(x.begin(), x.end(), [](double v) { return std::isfinite(v); });
}


// Sparse products ---------------------------------------------------------------------------------

/// The nonzeros of the row-major (n, n) matrix m by rows.
Csr aux_csr(const std::vector<double> &m, int64_t n) {
    Csr c;
    c.row_ptr.assign(1, 0);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            if (m[i * n + j] != 0) {
                c.col_idx.push_back(j);
                c.val.push_back(m[i * n + j]);
            }
        }
        c.row_ptr.push_back(static_cast<int64_t>(c.val.size()));
    }
    return c;
}

/// Keeps A in rows of nonzeros if fewer than a tenth of its entries are nonzero.
void aux_init_sparse(Expmat &E, const Tensor &A) {
    const int64_t n = A.shape()[0];
    Csr c = aux_csr(A.data(), n);
    if (c.val.size() < 0.1 * double(n) * double(n)) {
        E.sparse_a = true;
        E.a = std::move(c);
    }
}

/// x B / d for a dense x (n, n); `empty(k)` says row k of B has no entries and `add(k, xik, row)`
/// adds x_ik times it to a row of the result. Each entry adds its products in the order of k, but
/// a block of 8 rows reads a row of B once, from the cache, and the blocks run in parallel.
template <class Empty, class Add>
std::vector<double> aux_mul_rows(const std::vector<double> &x, int64_t n, double d,
                                 const Empty &empty, const Add &add) {
    constexpr int64_t kRows = 8;
    std::vector<double> out(n * n, 0.0);
    const int64_t blocks = (n + kRows - 1) / kRows;
    [[maybe_unused]] const int threads = threads_for(blocks, n * n);
#pragma omp parallel for num_threads(threads) schedule(dynamic) if (threads > 1)
    for (int64_t blk = 0; blk < blocks; ++blk) {
        [[maybe_unused]] const VerifyFlushDenormals flush; // the flag is per thread
        const int64_t i0 = blk * kRows, i1 = std::min(n, i0 + kRows);
        for (int64_t k = 0; k < n; ++k) {
            if (empty(k)) {
                continue;
            }
            for (int64_t i = i0; i < i1; ++i) {
                const double xik = x[i * n + k];
                if (xik != 0) {
                    add(k, xik, &out[i * n]);
                }
            }
        }
        for (int64_t e = i0 * n; e < i1 * n; ++e) {
            out[e] /= d;
        }
    }
    return out;
}

/// x B / d for a dense x (n, n) and a sparse B; B's rows skip the zero entries of x.
std::vector<double> aux_mul_csr(const std::vector<double> &x, const Csr &B, int64_t n, double d) {
    return aux_mul_rows(
        x, n, d, [&](int64_t k) { return B.row_ptr[k] == B.row_ptr[k + 1]; },
        [&](int64_t k, double xik, double *row) {
            for (int64_t q = B.row_ptr[k]; q < B.row_ptr[k + 1]; ++q) {
                row[B.col_idx[q]] += xik * B.val[q];
            }
        });
}

/// The rows of the (n, n) matrix m by band; the stored share of the entries is the density.
Banded aux_banded(const std::vector<double> &m, int64_t n) {
    Banded b;
    b.n = n;
    b.lo.assign(n, 0);
    b.hi.assign(n, 0);
    b.offset.assign(n + 1, 0);
    for (int64_t k = 0; k < n; ++k) {
        const double *row = &m[k * n];
        int64_t lo = 0, hi = n;
        while (lo < hi && row[lo] == 0) {
            ++lo;
        }
        while (hi > lo && row[hi - 1] == 0) {
            --hi;
        }
        if (lo == hi) {
            lo = hi = 0;
        }
        b.lo[k] = lo;
        b.hi[k] = hi;
        b.val.insert(b.val.end(), row + lo, row + hi);
        b.offset[k + 1] = static_cast<int64_t>(b.val.size());
    }
    return b;
}

/// x B / d for a dense x (n, n) and B by band: contiguous rows, which the compiler vectorizes;
/// the zeros inside a band add zeros to the entries.
std::vector<double> aux_mul_band(const std::vector<double> &x, const Banded &B, int64_t n,
                                 double d) {
    return aux_mul_rows(
        x, n, d, [&](int64_t k) { return B.lo[k] == B.hi[k]; },
        [&](int64_t k, double xik, double *row) {
            const double *v = &B.val[B.offset[k]] - B.lo[k];
            for (int64_t j = B.lo[k]; j < B.hi[k]; ++j) {
                row[j] += xik * v[j];
            }
        });
}

/// The multiplications that square m are cheaper as sparse rows than as a dense product.
bool aux_sparse_square_wins(const std::vector<double> &m, int64_t n) {
    std::vector<double> row_count(n, 0.0), col_count(n, 0.0);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            if (m[i * n + j] != 0) {
                row_count[i] += 1;
                col_count[j] += 1;
            }
        }
    }
    double flops = 0;
    for (int64_t k = 0; k < n; ++k) {
        flops += col_count[k] * row_count[k];
    }
    return flops < 0.1 * double(n) * double(n) * double(n);
}


// The exponential and the Taylor sums -------------------------------------------------------------

/// e^{A time_step} by scaling and squaring with a Taylor series of the scaled A, whose terms are
/// products with sparse A; the first squarings stay sparse too. A dense A uses the backend.
Tensor aux_expm(const Tensor &A, const Expmat &E, double time_step) {
    if (!E.sparse_a) {
        return (A * time_step).expm();
    }
    const int64_t n = A.shape()[0];
    // The scaled norm the series takes: 2^k / k! is below 1e-18 at k = 27.
    const double theta = 2.0;
    std::vector<double> col_sum(n, 0.0);
    for (std::size_t q = 0; q < E.a.val.size(); ++q) {
        col_sum[E.a.col_idx[q]] += std::abs(E.a.val[q]);
    }
    const double norm1 = *std::max_element(col_sum.begin(), col_sum.end()) * time_step;
    const bool scaled = norm1 > theta && std::isfinite(norm1);
    const int s = scaled ? static_cast<int>(std::ceil(std::log2(norm1 / theta))) : 0;
    const double h = std::ldexp(time_step, -s);
    // The Taylor series of e^{A h}: term_k = term_{k-1} (A h) / k, summed until it is negligible.
    Csr X = E.a;
    for (double &v : X.val) {
        v *= h;
    }
    std::vector<double> sum(n * n, 0.0), term(n * n, 0.0);
    for (int64_t i = 0; i < n; ++i) {
        sum[i * n + i] = term[i * n + i] = 1.0;
    }
    for (int k = 1; k <= 60; ++k) {
        term = aux_mul_csr(term, X, n, k);
        double max_term = 0, max_sum = 0;
        for (std::size_t i = 0; i < sum.size(); ++i) {
            sum[i] += term[i]; // a NaN stays in the sum, so the stop may overlook it
            max_term = std::max(max_term, std::abs(term[i]));
            max_sum = std::max(max_sum, std::abs(sum[i]));
        }
        if (max_term <= numerics::kExpmTermRatio * max_sum) {
            break;
        }
    }
    // Square back up to e^{A time_step}; sparse products while they are cheaper than a dense one.
    int squared = 0;
    while (squared < s && aux_sparse_square_wins(sum, n)) {
        const Csr c = aux_csr(sum, n);
        const Banded b = aux_banded(sum, n);
        sum = b.val.size() < 3 * c.val.size() ? aux_mul_band(sum, b, n, 1.0)
                                              : aux_mul_csr(sum, c, n, 1.0);
        ++squared;
    }
    Tensor result = Tensor::like(A, sum, {n, n});
    for (; squared < s; ++squared) {
        result = result.matmul(result);
    }
    return result;
}

/// A^i / i! as a tensor.
Tensor aux_power_tensor(Expmat &E, const Tensor &A, int i) {
    const int64_t n = A.shape()[0];
    return Tensor::like(A, E.powers->power(i), {n, n});
}


// The solutions of a step ------------------------------------------------------------------------

/// An interval matrix of lower and upper bounds as its center and radius.
IntMat aux_center_radius(const Tensor &A, const VerifyCorrection &M) {
    const int64_t n = A.shape()[0];
    std::vector<double> rad(M.inf.size()), cen(M.inf.size());
    for (std::size_t i = 0; i < rad.size(); ++i) {
        rad[i] = 0.5 * (M.sup[i] - M.inf[i]);
        cen[i] = M.inf[i] + rad[i];
    }
    return {Tensor::like(A, cen, {n, n}), Tensor::like(A, rad, {n, n})};
}

/// The interval matrices F (state) and G (input, if isu) of the curvature enlargement: Taylor sums
/// with their stop and a remainder; false if a sum needs more than kMaxEta - 1 terms or its
/// remainder fails.
bool aux_intmat(const Tensor &A, bool isu, Expmat &E, double time_step, IntMat &F, IntMat &G) {
    const std::optional<VerifyCorrection> f =
        priv_verify_correction_state(*E.powers, E.scales, time_step);
    if (!f) {
        return false;
    }
    F = aux_center_radius(A, *f);
    if (!isu) {
        G = IntMat{A.zeros_like(), A.zeros_like()};
        return true;
    }
    const std::optional<VerifyCorrection> g =
        priv_verify_correction_input(*E.powers, E.scales, time_step);
    if (!g) {
        return false;
    }
    G = aux_center_radius(A, *g);
    return true;
}

/// The particular solution int_0^dt e^{A s} ds X without A^-1 (wrong for a nearly singular A): the
/// series for h = dt / 2^k with |A h| <= 1/2, doubled by P(2h) = P(h) + e^{Ah} P(h); empty if not
/// finite. Its rounding error, of the order eps max(1, |A| dt) |P|, is in no distance.
std::optional<Tensor> aux_particular(const Tensor &A, const Tensor &X, const Expmat &E,
                                     double time_step) {
    constexpr double kNorm = 0.5;
    constexpr int kTerms = 20; // the next term is below 1e-26 |X| h
    const std::vector<double> rows = A.abs().sum(-1, true).data();
    double norm = 0;
    for (double r : rows) {
        norm = lean_maximum(norm, r * time_step);
    }
    if (!std::isfinite(norm)) {
        return std::nullopt;
    }
    const int doublings = norm > kNorm ? static_cast<int>(std::ceil(std::log2(norm / kNorm))) : 0;
    const double h = std::ldexp(time_step, -doublings);
    // the series of the small step
    Tensor term = X * h, P = term;
    for (int k = 2; k <= kTerms; ++k) {
        term = A.matmul(term) * (h / k);
        P = P + term;
    }
    // the doublings
    if (doublings > 0) {
        Tensor D = aux_expm(A, E, h);
        for (int k = 0; k < doublings; ++k) {
            P = P + D.matmul(P);
            D = D.matmul(D);
        }
    }
    return aux_all_finite(P.data()) ? std::optional<Tensor>(P) : std::nullopt;
}

/// The generators of the outer approximation of the particular solution of U over one step,
/// [dt G, A dt^2/2 G, ...]; empty if the series needs kMaxEta terms.
std::optional<Tensor> aux_over_pu(const Tensor &A, const Tensor &GU, Expmat &E, double time_step) {
    std::vector<Tensor> parts{GU * time_step};
    std::vector<double> diag = parts[0].abs_sum().data();
    for (int eta = 1;;) {
        const Tensor add =
            aux_power_tensor(E, A, eta).matmul(GU) * (std::pow(time_step, eta + 1) / (eta + 1));
        const std::vector<double> add_diag = add.abs().sum(-1, true).data();
        bool stop = true;
        for (std::size_t i = 0; i < diag.size(); ++i) {
            stop = stop && add_diag[i] <= machine_eps() * diag[i];
            diag[i] += add_diag[i];
        }
        parts.push_back(add);
        if (stop) {
            break;
        }
        if (++eta == kMaxEta) {
            return std::nullopt;
        }
    }
    return Tensor::concat(parts, -1);
}


// Specifications ----------------------------------------------------------------------------------

/// The halfspaces of the specifications as safe sets C y <= d, with unit normals if normalize (the
/// sound algorithm keeps the rows, so the halfspace is exactly the specification's): an unsafe
/// set a'y <= b is the safe set -a'y <= -b.
SpecRows aux_spec_rows(const std::vector<Specification> &specs, bool normalize = true) {
    SpecRows rows;
    // a halfspace with a unit normal: scaling does not change which points satisfy it
    auto add = [&](const SpecRow &h, double sign, const TimeSpan &window) {
        const std::vector<double> &a = h.a; // a nonzero row of p entries (checked by verify)
        double norm = 0;
        for (double v : a) {
            norm += v * v;
        }
        norm = normalize ? std::sqrt(norm) : 1.0;
        for (double v : a) {
            rows.Cs.push_back(sign * v / norm);
        }
        rows.ds.push_back(sign * h.b / norm);
        rows.window.push_back({window.first, window.second});
        ++rows.nr;
    };
    for (const Specification &spec : specs) {
        const std::vector<SpecRow> halfspaces = priv_spec_rows(spec);
        const TimeSpan window =
            spec.time().value_or(TimeSpan{0.0, std::numeric_limits<double>::infinity()});
        // Each halfspace of a safe set is a row of its own: the set holds if all of them do.
        switch (spec.type()) {
        case SpecType::safe_set:
            for (const SpecRow &h : halfspaces) {
                add(h, 1.0, window);
            }
            break;
        case SpecType::unsafe_set:
            add(halfspaces[0], -1.0, window); // one halfspace (checked by verify)
            break;
        default:
            CORA_FAIL(Error::wrong_value, "unknown specification type");
        }
    }
    return rows;
}

/// The unverified times at the start: per halfspace, its window up to t_final.
template <class Time>
auto aux_open_times(const SpecRows &rows, double t_final) {
    std::vector<std::vector<std::array<Time, 2>>> open;
    for (const std::array<double, 2> &w : rows.window) {
        open.push_back({{Time(w[0]), Time(std::min(w[1], t_final))}});
    }
    return open;
}

/// Whether a halfspace with the window w is required at the exact time t.
bool aux_required(const std::array<double, 2> &w, const ExactTime &t) {
    return ExactTime(w[0]) <= t && (std::isinf(w[1]) || t <= ExactTime(w[1]));
}

/// Tells why a run ends without a verdict: neither verified nor falsified.
void aux_warn_undecided(const std::string &reason) {
    warn(Warning::unreliable, "the specification is reported as not verified, though it was not "
                              "decided: " +
                                  reason);
}

/// The step size after a pass that does not decide; false if it is below the smallest one.
bool aux_shrink(double &time_step, double factor) {
    time_step *= factor;
    return !(time_step < numerics::kMinTimeStep);
}

/// The count of steps as an int with room for one more (the time points); empty if it has none.
std::optional<int> aux_step_count(double steps) {
    if (!(steps >= 0 && steps < double(std::numeric_limits<int>::max()))) {
        aux_warn_undecided("the time horizon needs more steps than an int counts");
        return std::nullopt;
    }
    return static_cast<int>(steps);
}

/// The largest step size <= time_step0 that hits t_final with a whole number of steps.
double aux_time_step(double time_step0, double t_final) {
    return t_final / std::ceil(t_final / time_step0);
}

/// The initial state c + G sign(l'G) of R0 that reaches the support value of row `row` of ltg.
Tensor aux_extreme_x0(const Zonotope &R0, const std::vector<double> &ltg, std::size_t row) {
    const int64_t m0 = R0.nr_generators();
    std::vector<double> sgn(m0);
    for (int64_t j = 0; j < m0; ++j) {
        const double v = ltg[row * m0 + j];
        sgn[j] = (v > 0) - (v < 0);
    }
    return aux_center_column(R0) +
           aux_generator_columns(R0).matmul(Tensor::like(aux_center_column(R0), sgn, {m0, 1}));
}


/// The hit of row `row` at time t; empty if its distance or the initial state is not finite.
std::optional<Falsification> aux_falsification(const Zonotope &R0, const std::vector<double> &ltg,
                                               std::size_t row, double t, double distance) {
    const Tensor x0 = aux_extreme_x0(R0, ltg, row);
    if (!std::isfinite(distance) || !aux_all_finite(x0.data())) {
        return std::nullopt;
    }
    return Falsification{x0, t};
}


// Propagation of the directions -------------------------------------------------------------------

/// The rows l_0 = l0, l_{k+1} = l_k D for k < N of one direction, row-major (N + 1, n), each
/// entry summed as the backend's dense product (1, n) x (n, n) sums it: blocks of rows of D,
/// the terms of a block in order from zero, the blocks added in order; zero terms are skipped.
std::vector<double> aux_propagate(const std::vector<double> &l0, const Banded &D, int N,
                                  bool flush = true) {
    const int64_t n = D.n;
    const int64_t block = n < 128 ? n : (n * 8 < 32000 ? 16 : 4);
    std::vector<double> lt(std::size_t(N + 1) * n, 0.0);
    std::copy(l0.begin(), l0.end(), lt.begin());
    [[maybe_unused]] const int threads = threads_for(n, static_cast<long long>(D.val.size()));
#pragma omp parallel num_threads(threads) if (threads > 1)
    {
        std::optional<VerifyFlushDenormals> flushing; // the flag is per thread
        if (flush) {
            flushing.emplace();
        }
#ifdef _OPENMP
        const int64_t t = omp_get_thread_num(), nt = omp_get_num_threads();
#else
        const int64_t t = 0, nt = 1;
#endif
        const int64_t c0 = n * t / nt, c1 = n * (t + 1) / nt;
        std::vector<double> sum(c1 - c0);
        // one step: every thread sums its own columns of the next row from the row before
        for (int step = 0; step < N; ++step) {
            const double *x = &lt[std::size_t(step) * n];
            double *y = &lt[std::size_t(step + 1) * n];
            // the block size of Eigen's gemv: 16 rows of D (4 from n = 4000, all below n = 128)
            for (int64_t k0 = 0; k0 < n; k0 += block) {
                std::fill(sum.begin(), sum.end(), 0.0);
                for (int64_t k = k0; k < std::min(n, k0 + block); ++k) {
                    const double xk = x[k];
                    const int64_t j0 = std::max(c0, D.lo[k]), j1 = std::min(c1, D.hi[k]);
                    if (xk == 0 || j0 >= j1) {
                        continue;
                    }
                    const double *v = &D.val[D.offset[k] - D.lo[k]];
                    for (int64_t j = j0; j < j1; ++j) {
                        sum[j - c0] += xk * v[j];
                    }
                }
                for (int64_t j = c0; j < c1; ++j) {
                    y[j] += sum[j - c0];
                }
            }
            // the next row needs this one whole
#pragma omp barrier
        }
    }
    return lt;
}


// Propagation -------------------------------------------------------------------------------------

/// Propagates the directions for N steps and gathers the distances of the affine solution
/// (time points) and of the curvature enlargement (time intervals) to every halfspace.
Pass aux_pass(const Zonotope &R0, const Tensor &l_t, const std::vector<double> &ds, bool isu,
              const Tensor &Delta, const Tensor &Pu, const Tensor &u, const IntMat &F,
              const IntMat &G, int N, bool host_rows) {
    const int S = static_cast<int>(ds.size());
    const int64_t m0 = R0.nr_generators();
    Pass pass;
    const int64_t n = Delta.shape()[0];
    // one direction of a sparse system on Eigen: the banded rows of Delta on the host, in threads
    const bool host = host_rows && Delta.products_as_eigen();
    const Banded D = (S == 1 && n >= 128 && host) ? aux_banded(Delta.data(), n) : Banded{};
    const bool wide = !D.val.empty() && threads_for(n, static_cast<long long>(D.val.size())) > 1;
    if (!D.val.empty() && (wide || double(D.val.size()) < 0.6 * double(n) * double(n))) {
        pass.LT = Tensor::like(l_t, aux_propagate(l_t.data(), D, N), {N + 1, n});
    } else {
        std::vector<Tensor> rows{l_t};
        for (int k = 0; k < N; ++k) {
            rows.push_back(rows.back().matmul(Delta));
        }
        pass.LT = Tensor::concat(rows, -2);
    }
    const std::vector<double> ltc = pass.LT.matmul(aux_center_column(R0)).data();
    pass.ltg = pass.LT.matmul(aux_generator_columns(R0)).data();

    // The accumulated particular solution of the constant input, projected on l.
    std::vector<double> PuProj;
    if (isu && N > 0) {
        std::vector<Tensor> cols;
        Tensor P = Pu.zeros_like();
        cols.reserve(N);
        for (int k = 0; k < N; ++k) {
            cols.push_back(P = Delta.matmul(P) + Pu);
        }
        PuProj = l_t.matmul(Tensor::concat(cols, -1)).data();
    }
    pass.affine_tp.assign(std::size_t(N + 1) * S, 0.0);
    for (int k = 0; k <= N; ++k) {
        for (int s = 0; s < S; ++s) {
            const std::size_t r = std::size_t(k) * S + s;
            double sum_abs = 0;
            for (int64_t j = 0; j < m0; ++j) {
                sum_abs += std::abs(pass.ltg[r * m0 + j]);
            }
            const double Pus = (isu && k > 0) ? PuProj[std::size_t(s) * N + (k - 1)] : 0.0;
            pass.affine_tp[r] = -ds[s] + ltc[r] + sum_abs + Pus;
        }
    }

    // The curvature term F R0 + G u, evaluated along l_k for k < N.
    const Tensor cx = F.center.matmul(aux_center_column(R0)),
                 G1x = F.center.matmul(aux_generator_columns(R0));
    const Tensor G2x = F.rad.matmul(
        Tensor::concat({aux_center_column(R0), aux_generator_columns(R0)}, -1).abs().sum(-1, true));
    std::vector<Tensor> W{cx, G2x};
    if (isu) {
        W.push_back(G.center.matmul(u));
        W.push_back(G.rad.matmul(u.abs()));
    }
    // the boxes F_r |X0| and G_r |u| about the origin have the support |l|' v, not |l' v| (CORA)
    std::vector<Tensor> Wc{cx}, Wr{G2x};
    if (isu) {
        Wc.push_back(W[2]);
        Wr.push_back(W[3]);
    }
    const int64_t nw = static_cast<int64_t>(Wc.size());
    const std::vector<double> lw = pass.LT.matmul(Tensor::concat(Wc, -1)).data();
    const std::vector<double> lr = pass.LT.abs().matmul(Tensor::concat(Wr, -1)).data();
    const std::vector<double> lg1 = pass.LT.matmul(G1x).data();
    pass.Cbloat.assign(std::size_t(N) * S, 0.0);
    for (std::size_t r = 0; r < pass.Cbloat.size(); ++r) {
        double sum_abs = 0;
        for (int64_t j = 0; j < m0; ++j) {
            sum_abs += std::abs(lg1[r * m0 + j]);
        }
        double c = lw[r * nw] + sum_abs + lr[r * nw];
        if (isu) {
            c = (c + lw[r * nw + 1]) + lr[r * nw + 1];
        }
        pass.Cbloat[r] = c;
    }
    // per row the bound is the center term, the absolute generator sums and the particular terms
    return pass;
}


// The sound pass ----------------------------------------------------------------------------------

// Sound in the nearest model, as the oracle's `nearest`: no rounding terms, so FTZ is no loss.

constexpr int kStepsDiv = 100; // the first step size is t_final / ceil(t_final / (t_final/100))
constexpr double kBoundLimit = 536870912.0; // 2^29: the largest exponent of the growth bound

/// sum_{j = n-1 .. 0} f(j), each term added in front of the sum of the later ones.
template <class F>
double aux_sum_up(int64_t n, const F &f) {
    double sum = 0;
    for (int64_t j = n - 1; j >= 0; --j) {
        sum = f(j) + sum;
    }
    return sum;
}

// The input's boxes -------------------------------------------------------------------------------

/// The input in state space, B u_c and B G_U (row-major (n, k)), as
/// LinearSys.verifySupportFuncFloat brackets them (points at nearest), and whether either is not
/// zero.
struct SoundInput {
    std::vector<double> u0, M;
    int64_t k = 0;
    bool has_u = false, has_m = false;
};

/// What a run keeps over its passes: the scales, the growth bound kappa e^{t mu}, the initial set's
/// bounds, the rows C_s C and their errors (0 at nearest), the input.
struct SoundRun {
    std::vector<double> s, v, d, E0;
    Intervals window; // the times at which each row is required
    double kappa = 1, mu = 0, beta_x = 0;
    Tensor L; // (S, n)
    int S = 0;
    SoundInput in;
};

/// One step's input at dt (LinearSys.verifyInputSolutionFloat and the box of G u0): the box of w =
/// (int_0^dt e^{sA} ds) u0, the orders P_i M (i < eta, each (n, k)) and their sum, the remainder
/// rho, the box of G u0, and the bounds beta of their scaled row sums.
struct SoundInputBoxes {
    std::vector<double> w_lo, w_hi, Vs, rho, g_lo, g_hi;
    std::vector<std::vector<double>> V;
    double beta_w = 0, beta_g = 0, beta_u = 0;
};


// The support bounds ------------------------------------------------------------------------------

/// The support bounds of X0 = <c, G> along the rows `ltc`, `ltg` (rows of LT times c and G), with
/// the errors E: (lc + sum_j |lg_j|) + E beta and (lc + sum_j |lg_j|) - E beta.
struct SupportBounds {
    std::vector<double> up, down, base;
};
SupportBounds aux_support_bounds(const std::vector<double> &ltc, const std::vector<double> &ltg,
                                 int64_t m0, const std::vector<double> &E, double beta) {
    SupportBounds b{std::vector<double>(ltc.size()), std::vector<double>(ltc.size()),
                    std::vector<double>(ltc.size())};
    for (std::size_t r = 0; r < ltc.size(); ++r) {
        const double g = aux_sum_up(m0, [&](int64_t j) { return std::abs(ltg[r * m0 + j]); });
        const double base = ltc[r] + g;
        b.base[r] = base;
        b.up[r] = base + E[r] * beta;
        b.down[r] = base - E[r] * beta;
    }
    return b;
}

/// The upper bound e^a at nearest: (1 + h + 2h^2)^(2^30) for h = a / 2^30 (halvings exact).
double aux_exp_up(double a) {
    constexpr int kDepth = 30;
    double h = a;
    for (int i = 0; i < kDepth; ++i) {
        h *= 0.5;
    }
    double u = (1.0 + h) + (h * h + h * h);
    for (int i = 0; i < kDepth; ++i) {
        u = u * u;
    }
    return u;
}

/// The smallest N with N dt >= tf, exactly; empty if an int does not hold it.
std::optional<int> aux_steps_to(const ExactTime &tf, double dt) {
    const std::optional<int> estimate = aux_step_count(std::ceil(tf.nearest() / dt));
    if (!estimate) {
        return std::nullopt;
    }
    int N = *estimate;
    const ExactTime step(dt);
    while (step.times(static_cast<std::uint32_t>(N)) < tf) {
        ++N;
    }
    while (N > 0 && tf <= step.times(static_cast<std::uint32_t>(N - 1))) {
        --N;
    }
    return N;
}

// The input's series ------------------------------------------------------------------------------

/// max(0, max_l x_l / s_l).
double aux_scaled_max(const std::vector<double> &x, const std::vector<double> &s) {
    double beta = 0;
    for (std::size_t l = 0; l < x.size(); ++l) {
        beta = lean_maximum(beta, x[l] / s[l]);
    }
    return beta;
}

/// LinearSys.step_verifySupportInputBoxesFloat at nearest: the input's solution
/// (priv_verify_input_solution) and G u0; empty if a series does not stop by order 74.
std::optional<SoundInputBoxes> aux_input_boxes(Expmat &E, const SoundRun &run, int64_t n,
                                               double dt) {
    const SoundInput &in = run.in;
    const int64_t k = in.k;
    const std::size_t nk = std::size_t(n) * k;
    SoundInputBoxes b;
    b.w_lo.assign(n, 0.0);
    b.w_hi.assign(n, 0.0);
    b.Vs.assign(nk, 0.0);
    b.rho.assign(n, 0.0);
    b.g_lo.assign(n, 0.0);
    b.g_hi.assign(n, 0.0);
    // the input's solution, shared with the zonotope pass
    if (in.has_u || in.has_m) {
        std::optional<VerifyInputSolution> I =
            priv_verify_input_solution(*E.powers, E.scales, dt, in.u0, in.M, k);
        if (!I) {
            return std::nullopt;
        }
        b.w_lo = std::move(I->w_lo);
        b.w_hi = std::move(I->w_hi);
        b.V = std::move(I->V);
        b.Vs = std::move(I->Vs);
        b.rho = std::move(I->rho);
    }
    // G u0, the box of the constant input's curvature term
    if (in.has_u) {
        const std::optional<VerifyCorrection> G =
            priv_verify_correction_input(*E.powers, E.scales, dt);
        if (!G || !aux_all_finite(G->inf) || !aux_all_finite(G->sup)) {
            return std::nullopt;
        }
        for (int64_t l = 0; l < n; ++l) {
            double lo = 0, hi = 0;
            for (int64_t j = n - 1; j >= 0; --j) {
                const double u = in.u0[j];
                if (u == 0) { // G is finite
                    continue;
                }
                const double p = G->inf[std::size_t(l) * n + j] * u;
                const double q = G->sup[std::size_t(l) * n + j] * u;
                lo = lean_minimum(p, q) + lo;
                hi = lean_maximum(p, q) + hi;
            }
            b.g_lo[l] = lo;
            b.g_hi[l] = hi;
        }
    }
    // the bounds of the scaled row sums of w, G u0, and the orders with the remainder
    std::vector<double> mw(n), mg(n), mu(n);
    for (int64_t l = 0; l < n; ++l) {
        mw[l] = lean_maximum(std::abs(b.w_lo[l]), std::abs(b.w_hi[l])) + 0.0;
        mg[l] = lean_maximum(std::abs(b.g_lo[l]), std::abs(b.g_hi[l])) + 0.0;
        double acc = 0;
        for (const std::vector<double> &Vi : b.V) {
            double rs = 0;
            for (int64_t c = k - 1; c >= 0; --c) {
                rs = std::abs(Vi[std::size_t(l) * k + c]) + rs;
            }
            acc = acc + rs;
        }
        mu[l] = acc + b.rho[l];
    }
    b.beta_w = aux_scaled_max(mw, run.s);
    b.beta_g = aux_scaled_max(mg, run.s);
    b.beta_u = aux_scaled_max(mu, run.s);
    return b;
}

/// sum_{l = n-1 .. 0} max(x_l lo_l, x_l hi_l) and the same with min: the dot product of a row with
/// a box, from above and below.
std::array<double, 2> aux_box_dot(const double *x, const std::vector<double> &lo,
                                  const std::vector<double> &hi, int64_t n) {
    double up = 0, dn = 0;
    for (int64_t l = n - 1; l >= 0; --l) {
        const double a = x[l] * lo[l], b = x[l] * hi[l];
        up = lean_maximum(a, b) + up;
        dn = lean_minimum(a, b) + dn;
    }
    return {up, dn};
}


// One sound pass ----------------------------------------------------------------------------------

/// The outcome of a sound pass.
struct SoundPass {
    enum class Kind {
        not_converged,
        no_bound,
        too_large,
        overflow,
        falsified,
        decided
    } kind = Kind::decided;
    std::optional<Falsification> hit;    // the falsifying initial state and time
    std::vector<std::vector<char>> flag; // flag[q][k]: step k verified for halfspace q
    // hidden[q][k]: the error alone keeps the time point k from an answer for halfspace q
    std::vector<std::vector<char>> hidden;
    bool hit_after_end = false; // the last time point, rounded past the horizon, would be a hit
};

/// LinearSys.verifySupportPassFloat: N steps of dt; falsification at k dt <= T only. An overflow
/// in the matrices of the step counts as not converged, one in the distances ends the run.
SoundPass aux_sound_pass(const Tensor &A, Expmat &E, const SoundRun &run, const Zonotope &R0,
                         double dt, int N, const ExactTime &T, bool host_rows) {
    SoundPass out;
    const int64_t n = A.shape()[0];
    const int S = run.S;
    // the correction matrix F and the exponential with its radius, at dt
    const std::optional<VerifyCorrection> F = priv_verify_correction_state(*E.powers, E.scales, dt);
    if (!F || !aux_all_finite(F->inf) || !aux_all_finite(F->sup)) {
        out.kind = SoundPass::Kind::not_converged;
        return out;
    }
    const std::optional<VerifyExpBall> ball = priv_verify_exp_ball(A, E.scales, dt);
    if (!ball || !std::isfinite(ball->r) || !aux_all_finite(ball->D.data())) {
        out.kind = SoundPass::Kind::not_converged;
        return out;
    }
    // the input's boxes at dt
    const std::optional<SoundInputBoxes> inb = aux_input_boxes(E, run, n, dt);
    if (!inb) {
        out.kind = SoundPass::Kind::not_converged;
        return out;
    }
    // the columns of the products with the rows l_k: along l (wp) and |l| (wa)
    const int64_t m0 = R0.nr_generators();
    const bool has_input = run.in.has_u || run.in.has_m;
    const int64_t k_in = has_input ? run.in.k : 0;
    const int64_t nv = has_input ? static_cast<int64_t>(inb->V.size()) : 0;
    const int64_t wp = 2 * (1 + m0) + (k_in > 0 && nv > 0 ? nv * k_in + k_in : 0);
    const int64_t wa = has_input ? 3 : 2;
    if (priv_verify_pass_bytes(N, S, n, wp + wa) > kPassBytes) {
        out.kind = SoundPass::Kind::too_large;
        return out;
    }
    // F = [Fc +- Fr] and the products the curvature term needs
    const std::size_t nn = std::size_t(n) * n;
    std::vector<double> Fc(nn), Fr(nn), Fm(nn);
    for (std::size_t e = 0; e < nn; ++e) {
        Fc[e] = F->inf[e] + (F->sup[e] - F->inf[e]) * 0.5;
        Fr[e] = lean_maximum(F->sup[e] - Fc[e], Fc[e] - F->inf[e]);
        Fm[e] = std::abs(Fc[e]) + Fr[e];
    }
    // the boxes F_c c, F_c G and F_r v, and beta_f >= |F| v / s
    const Tensor Fct = Tensor::like(A, Fc, {n, n});
    const Tensor wc = Fct.matmul(aux_center_column(R0)), WG = Fct.matmul(aux_generator_columns(R0));
    const Tensor vt = Tensor::like(A, run.v, {n, 1});
    const Tensor wr = Tensor::like(A, Fr, {n, n}).matmul(vt);
    const std::vector<double> fv = Tensor::like(A, Fm, {n, n}).matmul(vt).data();
    double beta_f = 0;
    for (int64_t i = 0; i < n; ++i) {
        beta_f = lean_maximum(beta_f, fv[i] / run.s[i]);
    }
    // the growth bound over N dt
    const double a = lean_maximum(run.mu, 0.0) * (double(N) * dt);
    if (!(a <= kBoundLimit)) {
        out.kind = SoundPass::Kind::no_bound;
        return out;
    }
    // Y = max(1, kappa e^{mu+ N dt}), with CORALean's maximum
    const double ky = run.kappa * aux_exp_up(a);
    const double Y = 1.0 <= ky ? ky : (ky < 1.0 ? 1.0 : 1.0 + ky);
    // the rows l_k (k * S + q), propagated by D
    const Tensor &D = ball->D;
    const int64_t nd = D.shape()[0];
    const bool host = host_rows && D.products_as_eigen();
    const Banded Db = (S == 1 && nd >= 128 && host) ? aux_banded(D.data(), nd) : Banded{};
    Tensor LT;
    if (!Db.val.empty() && (threads_for(nd, static_cast<long long>(Db.val.size())) > 1 ||
                            double(Db.val.size()) < 0.6 * double(nd) * double(nd))) {
        LT = Tensor::like(run.L, aux_propagate(run.L.data(), Db, N, false), {N + 1, n});
    } else {
        std::vector<Tensor> rows{run.L};
        for (int64_t k = 0; k < N; ++k) {
            rows.push_back(rows.back().matmul(D));
        }
        LT = Tensor::concat(rows, -2);
    }
    // along every row by l: c, G, F_c c, F_c G, P_i M and their sum; by |l|: F_r v, s and rho
    const int64_t mw = WG.shape()[1]; // m0
    std::vector<Tensor> cols{aux_center_column(R0)};
    if (m0 > 0) {
        cols.push_back(aux_generator_columns(R0));
    }
    cols.push_back(wc);
    if (mw > 0) {
        cols.push_back(WG);
    }
    if (k_in > 0 && nv > 0) {
        // the orders side by side, order by order
        std::vector<double> cat(std::size_t(n) * k_in * nv);
        for (int64_t l = 0; l < n; ++l) {
            for (int64_t i = 0; i < nv; ++i) {
                for (int64_t c = 0; c < k_in; ++c) {
                    cat[(std::size_t(l) * nv + i) * k_in + c] =
                        inb->V[std::size_t(i)][std::size_t(l) * k_in + c];
                }
            }
        }
        cols.push_back(Tensor::like(A, cat, {n, nv * k_in}));
        cols.push_back(Tensor::like(A, inb->Vs, {n, k_in}));
    }
    const std::vector<double> lp = LT.matmul(Tensor::concat(cols, -1)).data();
    const Tensor LTabs = LT.abs();
    std::vector<Tensor> acols{wr, Tensor::like(A, run.s, {n, 1})};
    if (has_input) {
        acols.push_back(Tensor::like(A, inb->rho, {n, 1}));
    }
    const std::vector<double> la = LTabs.matmul(Tensor::concat(acols, -1)).data();
    // the columns of the two products, row by row
    const std::size_t rows = std::size_t(N + 1) * S;
    auto columns = [&](const std::vector<double> &P, int64_t width, int64_t from, int64_t count) {
        std::vector<double> out_cols(rows * std::size_t(count));
        for (std::size_t r = 0; r < rows; ++r) {
            for (int64_t j = 0; j < count; ++j) {
                out_cols[r * count + j] = P[r * width + from + j];
            }
        }
        return out_cols;
    };
    const std::vector<double> ltc = columns(lp, wp, 0, 1);
    const std::vector<double> ltg = columns(lp, wp, 1, m0);
    const std::vector<double> lw = columns(lp, wp, 1 + m0, 1);
    const std::vector<double> lg1 = columns(lp, wp, 2 + m0, mw);
    const std::vector<double> lv = columns(lp, wp, 2 + m0 + mw, k_in > 0 ? nv * k_in : 0);
    const std::vector<double> lvs = columns(lp, wp, 2 + m0 + mw + nv * k_in, k_in > 0 ? k_in : 0);
    const std::vector<double> lr = columns(la, wa, 0, 1);
    const std::vector<double> wn = columns(la, wa, 1, 1);
    const std::vector<double> lrho = has_input ? columns(la, wa, 2, 1) : std::vector<double>{};
    // the error sums acc_k = E0 + sum_{j<k} ||l_j||_s r and the errors Y acc_k
    std::vector<double> err(rows);
    {
        std::vector<double> acc = run.E0;
        for (int64_t k = 0; k <= N; ++k) {
            for (int q = 0; q < S; ++q) {
                const std::size_t r = std::size_t(k) * S + q;
                err[r] = Y * acc[q];
                acc[q] = acc[q] + wn[r] * ball->r;
            }
        }
    }
    const SupportBounds sb = aux_support_bounds(ltc, ltg, m0, err, run.beta_x);
    // the input along every row l_k, k < N: l'w, l'(G u0), the outer and inner support, summed
    const std::size_t steps = std::size_t(N) * S;
    std::vector<double> w_up(steps, 0.0), w_down(steps, 0.0), g_up(steps, 0.0), outer(steps, 0.0),
        inner(steps, 0.0), far_step(steps, 0.0), near_step(steps, 0.0);
    if (has_input) { // without an input every term is 0, as in CORALean
        const int64_t k = k_in;
        const std::vector<double> LTd = LT.data();
        [[maybe_unused]] const int threads = threads_for(static_cast<int64_t>(steps), n);
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
        for (int64_t ri = 0; ri < static_cast<int64_t>(steps); ++ri) {
            const auto r = static_cast<std::size_t>(ri);
            const double *x = &LTd[r * n];
            const double e = err[r];
            const std::array<double, 2> wd = aux_box_dot(x, inb->w_lo, inb->w_hi, n);
            const std::array<double, 2> gd = aux_box_dot(x, inb->g_lo, inb->g_hi, n);
            w_up[r] = (wd[0] + 0.0) + e * inb->beta_w;
            w_down[r] = (wd[1] + 0.0) - e * inb->beta_w;
            g_up[r] = (gd[0] + 0.0) + e * inb->beta_g;
            // the orders' |l' V_i,c| in their order, the remainder, the error
            double t1 = 0;
            for (int64_t i = 0; i < nv; ++i) {
                double rs = 0;
                for (int64_t c = k - 1; c >= 0; --c) {
                    rs = std::abs(lv[(r * nv + i) * k + c]) + rs;
                }
                t1 = t1 + rs;
            }
            const double t2 = lrho[r];
            outer[r] = (t1 + t2) + e * inb->beta_u;
            double mig = 0;
            for (int64_t c = k - 1; c >= 0; --c) {
                mig = std::abs(lvs[r * k + c]) + mig;
            }
            inner[r] = (mig - t2) - e * inb->beta_u;
            far_step[r] = wd[0] + (t1 + t2);
            near_step[r] = wd[1] + (mig - t2);
        }
    }
    // the sums over the steps before: cw, cwd (l'w), cov (outer), cin (inner), at k = 0 .. N
    const std::size_t rows_all = std::size_t(N + 1) * S;
    std::vector<double> cw(rows_all, 0.0), cwd(rows_all, 0.0), cov(rows_all, 0.0),
        cin(rows_all, 0.0);
    // the input's outer and inner sums without the errors, and the errors in them
    std::vector<double> far_sum(rows_all, 0.0), near_sum(rows_all, 0.0), share(rows_all, 0.0);
    for (int64_t k = 0; k < N; ++k) {
        for (int q = 0; q < S; ++q) {
            const std::size_t r = std::size_t(k) * S + q, next = r + S;
            far_sum[next] = far_sum[r] + far_step[r];
            near_sum[next] = near_sum[r] + near_step[r];
            share[next] = share[r] + (has_input ? err[r] * (inb->beta_w + inb->beta_u) : 0.0);
            cw[next] = cw[r] + w_up[r];
            cwd[next] = cwd[r] + w_down[r];
            cov[next] = cov[r] + outer[r];
            cin[next] = cin[r] + inner[r];
        }
    }
    // falsification: the first time point k dt <= T, in order, whose lower distance is above 0
    const ExactTime step(dt);
    for (int64_t k = 1; k <= N; ++k) {
        for (int q = 0; q < S; ++q) {
            const std::size_t r = std::size_t(k) * S + q;
            const double low = ((sb.down[r] + cwd[r]) + cin[r]) - run.d[q];
            if (!(0 < low)) {
                continue;
            }
            const ExactTime t = step.times(static_cast<std::uint32_t>(k));
            out.hit_after_end =
                out.hit_after_end || (T < t && k == N && aux_required(run.window[q], T));
            if (t <= T && aux_required(run.window[q], t)) {
                out.hit = aux_falsification(R0, ltg, r, t.nearest(), low);
            }
            if (out.hit) {
                out.kind = SoundPass::Kind::falsified;
                return out;
            }
        }
    }
    // the time points whose distance is smaller than its error, at any curvature
    out.hidden.assign(S, std::vector<char>(std::size_t(N) + 1, 0));
    for (int64_t k = 0; k <= N; ++k) {
        for (int q = 0; q < S; ++q) {
            const std::size_t r = std::size_t(k) * S + q;
            const double e = err[r] * run.beta_x + share[r];
            const double up = (sb.base[r] + far_sum[r]) - run.d[q];
            const double low = (sb.base[r] + near_sum[r]) - run.d[q];
            out.hidden[q][k] = (up < 0 && 0 <= up + e) || (0 < low && low - e <= 0);
        }
    }
    // the steps: the larger end, the curvature and the outer input; -Inf is no verdict
    out.flag.assign(S, std::vector<char>(N, 0));
    for (int64_t k = 0; k < N; ++k) {
        for (int q = 0; q < S; ++q) {
            const std::size_t r = std::size_t(k) * S + q, next = r + S;
            const double t2 = aux_sum_up(mw, [&](int64_t j) { return std::abs(lg1[r * mw + j]); });
            const double cb = ((lw[r] + t2) + lr[r]) + err[r] * beta_f;
            const double a0 = (sb.up[r] + cw[r]) - run.d[q];
            const double a1 = (sb.up[next] + cw[next]) - run.d[q];
            const double above = ((lean_maximum(a0, a1) + cb) + g_up[r]) + cov[next];
            if (!(std::isfinite(a0) && std::isfinite(a1) && std::isfinite(above))) {
                out.kind = SoundPass::Kind::overflow;
                return out;
            }
            out.flag[q][k] = above < 0;
        }
    }
    return out;
}


// The passes --------------------------------------------------------------------------------------

/// B u_c and B G_U, each entry summed from the last index down (at nearest),
/// and whether either is not zero; no input without B.
SoundInput aux_sound_input(const LinearSys &sys, const Zonotope &U, int64_t n) {
    SoundInput in;
    in.u0.assign(n, 0.0);
    if (!sys.B()) {
        return in;
    }
    const std::vector<double> B = sys.B()->data(), uc = U.center().data();
    const std::vector<double> GU = U.generators().data(); // one generator per row
    const int64_t q = sys.B()->shape()[1], k = U.nr_generators();
    in.k = k;
    in.M.assign(std::size_t(n) * k, 0.0);
    for (int64_t l = 0; l < n; ++l) {
        const double *Bl = &B[std::size_t(l) * q];
        in.u0[l] = aux_sum_up(q, [&](int64_t j) { return Bl[j] * uc[j]; });
        for (int64_t c = 0; c < k; ++c) {
            in.M[std::size_t(l) * k + c] =
                aux_sum_up(q, [&](int64_t j) { return Bl[j] * GU[std::size_t(c) * q + j]; });
        }
    }
    for (double v : in.u0) {
        in.has_u = in.has_u || v != 0;
    }
    for (double v : in.M) {
        in.has_m = in.has_m || v != 0;
    }
    return in;
}


// The sound run -----------------------------------------------------------------------------------

/// The first check of LinearSys.verifySupportFuncFloat, at nearest: a halfspace that the initial
/// set violates, by a lower distance above 0; it needs no growth bound.
std::optional<Falsification> aux_initial_hit(const SoundRun &run, const Zonotope &R0) {
    const std::vector<double> lc = run.L.matmul(aux_center_column(R0)).data();
    const std::vector<double> lg = run.L.matmul(aux_generator_columns(R0)).data();
    const SupportBounds b0 = aux_support_bounds(lc, lg, R0.nr_generators(), run.E0, run.beta_x);
    for (int q = 0; q < run.S; ++q) {
        const double low = b0.down[q] - run.d[q];
        if (!(0 < low && run.window[q][0] <= 0)) {
            continue;
        }
        if (std::optional<Falsification> hit = aux_falsification(R0, lg, q, 0.0, low)) {
            return hit;
        }
    }
    return std::nullopt;
}


// The growth bound --------------------------------------------------------------------------------

/// The growth bound kappa e^{mu t} of a system up to t_final, of an energy weight or a log norm.
struct GrowthBound {
    /// Whether the bound lets the certified loop answer: always, unless the errors that it scales
    /// hide a distance, or never (it overflows).
    enum class Reach { always, unless_hidden, never } reach = Reach::never;
    double kappa = 1, mu = 0;
};

/// The energy weight's bound, else the one of the balanced log norm; up to mu t_final = 1 the
/// errors stay of the size of the rounding.
GrowthBound aux_growth_bound(const std::vector<double> &a, const std::vector<double> &s, int64_t n,
                             double t_final) {
    using Reach = GrowthBound::Reach;
    if (const auto kappa = priv_verify_energy_growth(a, s, n, 1.0 / t_final)) {
        return {Reach::always, *kappa, 1.0 / t_final};
    }
    const double mu = priv_verify_log_norm_up(a, s, n);
    const double exponent = lean_maximum(mu, 0.0) * t_final;
    if (exponent <= 1.0) {
        return {Reach::always, 1.0, mu};
    }
    const bool finite = exponent <= kBoundLimit && std::isfinite(aux_exp_up(exponent));
    return {finite ? Reach::unless_hidden : Reach::never, 1.0, mu};
}

/// Whether the error hides the distance at a time point that is still unverified.
bool aux_hides_open_time(const SoundPass &pass, const std::vector<ExactIntervals> &unsat,
                         double dt) {
    const ExactTime step(dt);
    for (std::size_t q = 0; q < unsat.size(); ++q) {
        for (std::size_t k = 0; k < pass.hidden[q].size(); ++k) {
            if (!pass.hidden[q][k]) {
                continue;
            }
            const ExactTime t = step.times(static_cast<std::uint32_t>(k));
            if (std::any_of(unsat[q].begin(), unsat[q].end(),
                            [&](const auto &iv) { return iv[0] <= t && t <= iv[1]; })) {
                return true;
            }
        }
    }
    return false;
}

/// The step size next to dt (closer than 1e-12, relative) with a whole number of steps to the time
/// `to` that end at it or, by rounding only, just after it; dt if there is none.
double aux_step_onto(const ExactTime &to, double dt) {
    const double end = to.nearest(), count = std::round(end / dt);
    if (!(count >= 1 && count < double(std::numeric_limits<int>::max())) ||
        std::abs(count * dt - end) > numerics::kAtMaxStep * end) {
        return dt;
    }
    const auto k = static_cast<std::uint32_t>(count);
    double step = end / count;
    while (ExactTime(step).times(k) < to) {
        step = std::nextafter(step, std::numeric_limits<double>::infinity());
    }
    return step;
}

/// The hit at the horizon that N steps of dt miss because they end just after it: the pass with the
/// largest step size below dt whose N steps do not.
std::optional<Falsification> aux_hit_at_end(const Tensor &A, Expmat &E, const SoundRun &run,
                                            const Zonotope &R0, double dt, int N,
                                            const ExactTime &T) {
    while (T < ExactTime(dt).times(static_cast<std::uint32_t>(N))) {
        dt = std::nextafter(dt, 0.0);
    }
    return aux_sound_pass(A, E, run, R0, dt, N, T, E.sparse_a).hit;
}

/// The proven run: its result, or that no step size lets it answer (then without a verdict).
struct SoundVerdict {
    VerifyResult res;
    bool out_of_reach = false;
};

/// LinearSys.verifySupportFuncFloat at nearest; it stops where its growth bound is out of reach.
SoundVerdict aux_verify_sound(const LinearSys &sys, const Zonotope &R0, const Zonotope &U,
                              double t_final, const SpecRows &rows, Expmat &E,
                              std::chrono::steady_clock::time_point start) {
    using Reach = GrowthBound::Reach;
    VerifyResult res;
    auto finish = [&](bool out_of_reach = false) {
        res.computation_time = priv_seconds_since(start);
        if (res.verified || res.falsification) {
            res.decided_by = VerifyLoop::certified;
        }
        return SoundVerdict{res, out_of_reach};
    };
    const Tensor &A = sys.A();
    const int64_t n = A.shape()[0];
    // the run's constants: the scales, the growth bound, |c| + sum_j |g_j|, the rows C_s C
    SoundRun run;
    run.S = rows.nr;
    run.s = E.scales;
    const GrowthBound bound = aux_growth_bound(A.data(), run.s, n, t_final);
    run.kappa = bound.kappa;
    run.mu = bound.mu;
    run.d = rows.ds;
    run.window = rows.window;
    // the scales divide, so none may be 0 or Inf
    if (!std::all_of(run.s.begin(), run.s.end(),
                     [](double s) { return 0 < s && std::isfinite(s); })) {
        return finish(true);
    }
    // |c| + sum_j |g_j| and its largest scaled entry
    const std::vector<double> c = R0.center().data(), G = R0.generators().data();
    const int64_t m0 = R0.nr_generators();
    run.v.resize(n);
    for (int64_t i = 0; i < n; ++i) {
        run.v[i] =
            std::abs(c[i]) + aux_sum_up(m0, [&](int64_t j) { return std::abs(G[j * n + i]); });
        run.beta_x = lean_maximum(run.beta_x, run.v[i] / run.s[i]);
    }
    const Tensor Cs = Tensor::like(A, rows.Cs, {run.S, int64_t(rows.Cs.size()) / run.S});
    run.L = sys.C() ? Cs.matmul(*sys.C()) : Cs;
    run.E0.assign(run.S, 0.0); // the bracket of C_s C is a point at nearest
    run.in = aux_sound_input(sys, U, n);
    // the initial set
    res.falsification = aux_initial_hit(run, R0);
    if (res.falsification) {
        return finish();
    }
    if (bound.reach == Reach::never) {
        return finish(true);
    }
    double dt = aux_time_step(t_final / kStepsDiv, t_final);
    const ExactTime T(t_final);
    ExactTime tf = T;
    std::vector<ExactIntervals> unsat = aux_open_times<ExactTime>(rows, t_final);
    // the steps end at the horizon; not on lean, whose run is the proven one
    const bool onto_end = bound.reach == Reach::unless_hidden && !certifies(A);
    while (true) {
        if (onto_end) {
            dt = aux_step_onto(tf, dt);
        }
        // a pass of dt to tf: falsified, undecided, or its verified steps removed
        const std::optional<int> count = aux_steps_to(tf, dt);
        if (!count) {
            return finish();
        }
        const int N = *count;
        ++res.iterations;
        res.time_step = dt;
        res.num_steps = N;
        const SoundPass pass = aux_sound_pass(A, E, run, R0, dt, N, T, E.sparse_a);
        if (pass.kind == SoundPass::Kind::not_converged) {
            if (!aux_shrink(dt, kShrinkNonconverged)) {
                aux_warn_undecided(kNotConverged);
                return finish();
            }
            continue;
        }
        // the passes that end the run
        if (pass.kind == SoundPass::Kind::too_large) {
            aux_warn_undecided(kTooLarge);
            return finish();
        }
        if (pass.kind == SoundPass::Kind::overflow) {
            if (bound.reach == Reach::unless_hidden) {
                return finish(true);
            }
            aux_warn_undecided(kOverflow);
            return finish();
        }
        if (pass.kind == SoundPass::Kind::no_bound) {
            return finish();
        }
        if (pass.kind == SoundPass::Kind::falsified) {
            res.falsification = pass.hit;
            return finish();
        }
        if (onto_end && pass.hit_after_end) {
            res.falsification = aux_hit_at_end(A, E, run, R0, dt, N, T);
            if (res.falsification) {
                return finish();
            }
        }
        // the verified steps leave the unverified times
        bool all_verified = true;
        ExactTime last;
        for (int q = 0; q < run.S; ++q) {
            ExactTime t0;
            const ExactTime step(dt);
            for (int64_t k = 0; k < N; ++k) {
                const ExactTime t1 = t0 + step;
                if (pass.flag[q][k]) {
                    priv_verify_setdiff(unsat[q], t0, t1);
                }
                t0 = t1;
            }
            // what is left, and its latest end: the next pass's horizon
            for (const auto &iv : unsat[q]) {
                all_verified = false;
                if (last < iv[1]) {
                    last = iv[1];
                }
            }
        }
        if (all_verified) {
            break;
        }
        // a distance below its error: smaller steps do not help
        if (bound.reach == Reach::unless_hidden && aux_hides_open_time(pass, unsat, dt)) {
            return finish(true);
        }
        tf = last;
        if (!aux_shrink(dt, kShrinkFixed)) {
            return finish();
        }
    }
    res.verified = true;
    return finish();
}


// The run -----------------------------------------------------------------------------------------

/// One run of the verification by supports: the step size is tried, the distances are checked, and
/// the step shrinks until every halfspace holds or one is hit.
struct SfRun {
    // the problem and what it is run with
    const LinearSys &sys;
    const Zonotope &R0;
    const Zonotope &U;
    double t_final;       // the horizon, or the last unverified time without an uncertain input
    const double horizon; // the horizon
    const std::vector<Specification> &specs;
    std::chrono::steady_clock::time_point start;
    VerifyResult res;
    // the system and its input in canonical form
    const Tensor &A;
    CanonicalInput input;
    int64_t p;
    const Tensor &u, &GU;
    bool is_u, isu;
    // the halfspaces and the directions of the support function evaluations
    SpecRows rows;
    int S;
    Tensor CsT, l_t;
    const std::vector<double> &ds;
    // the powers of A, and what the verdict is made of
    Expmat E;
    std::optional<VerifyFlushDenormals> flush;
    double time_step;
    std::vector<ExactIntervals> unsat;
    bool decided = false;
    // the pass with the current step size
    int N = 0;
    IntMat F, G;
    Tensor Delta, Pu;
    Pass pass;
    std::vector<double> over_pu;

    /// The run for the system: x' = A x + u, u in B U (u_trans = B center(U), GU = B
    /// generators(U)), the directions l = (Cs C)' of the support function evaluations per
    /// halfspace, A^i / i!.
    SfRun(const LinearSys &sys_, const Zonotope &R0_, const Zonotope &U_, double t_final_,
          const std::vector<Specification> &specs_)
        : sys(sys_), R0(R0_), U(U_), t_final(t_final_), horizon(t_final_), specs(specs_),
          start(std::chrono::steady_clock::now()), A(sys_.A()),
          input(priv_canonical_input(sys_, U_)), p(input.p), u(input.u_trans), GU(input.GU),
          is_u(GU.shape()[1] > 0), isu(u.abs().sum().item() != 0), rows(aux_spec_rows(specs_)),
          S(rows.nr), CsT(Tensor::like(A, rows.Cs, {S, p})),
          l_t(sys_.C() ? CsT.matmul(*sys_.C()) : CsT), // (S, n)
          ds(rows.ds), time_step(aux_time_step(t_final_ / kStepsStart, t_final_)),
          unsat(aux_open_times<ExactTime>(rows, t_final_)) {
        E.powers.emplace(A.data(), A.shape()[0]);
        E.scales = priv_verify_balance_scales(A.data(), A.shape()[0]);
        aux_init_sparse(E, A);
    }

    /// The loop without a proof ends: the computation time is stored.
    void finish() {
        res.computation_time = priv_seconds_since(start);
        if (res.verified || res.falsification) {
            res.decided_by = VerifyLoop::second;
        }
        decided = true;
    }

    /// The proven algorithm; true if it ends the run. If its growth bound is out of reach, the loop
    /// without a proof goes on, and on lean, where a verdict needs a theorem, nothing does.
    bool proven_run() {
        SoundVerdict proven =
            aux_verify_sound(sys, R0, U, t_final, aux_spec_rows(specs, false), E, start);
        res = std::move(proven.res);
        if (proven.out_of_reach && certifies(A)) {
            aux_warn_undecided(kNoBound);
        }
        return !proven.out_of_reach || certifies(A);
    }

    /// The loop without a proof flushes denormals.
    void start_loop() { flush.emplace(); }

    /// The distance of the initial output set to each halfspace: > 0 means it is already violated.
    void check_initial_set() {
        const std::vector<double> lc = l_t.matmul(aux_center_column(R0)).data();
        const std::vector<double> lg = l_t.matmul(aux_generator_columns(R0)).data();
        const int64_t m0 = R0.nr_generators();
        for (int s = 0; s < S; ++s) {
            double sum_abs = 0;
            for (int64_t j = 0; j < m0; ++j) {
                sum_abs += std::abs(lg[s * m0 + j]);
            }
            const double distance = -ds[s] + lc[s] + sum_abs;
            if (distance > 0 && rows.window[s][0] <= 0 &&
                falsified(lg, std::size_t(s), 0.0, distance)) {
                return;
            }
        }
    }

    /// Whether the halfspace s is required at the time point t (the last one may round past the
    /// horizon).
    bool required(int s, double t) const {
        return rows.window[s][0] <= t && std::min(t, horizon) <= rows.window[s][1];
    }

    /// Ends the run with the hit of row `row` of ltg at time t, if its numbers are finite.
    bool falsified(const std::vector<double> &ltg, std::size_t row, double t, double distance) {
        res.falsification = aux_falsification(R0, ltg, row, t, distance);
        if (res.falsification) {
            finish();
        }
        return res.falsification.has_value();
    }

    /// Ends the run without a verdict.
    void undecided(const char *reason) {
        aux_warn_undecided(reason);
        finish();
    }

    /// Shrinks the step of a sum that does not converge, down to the smallest step size.
    void shrink_nonconverged() {
        if (!aux_shrink(time_step, kShrinkNonconverged)) {
            undecided(kNotConverged);
        }
    }

    /// Whether the pass with this many products per row stays below the memory limit; if not, the
    /// run ends without a verdict.
    bool fits(int64_t columns) {
        if (priv_verify_pass_bytes(N, S, A.shape()[0], columns) <= kPassBytes) {
            return true;
        }
        undecided(kTooLarge);
        return false;
    }

    /// Counts the pass: the number of steps of the step size time_step; false if no int holds it or
    /// the memory limit does not.
    bool begin_pass() {
        const std::optional<int> count = aux_step_count(std::round(t_final / time_step));
        if (!count) {
            finish();
            return false;
        }
        ++res.iterations;
        N = *count;
        res.time_step = time_step;
        res.num_steps = N;
        // along every row: the center and the generators, themselves and in F, the boxes, the input
        return fits(2 * (1 + R0.nr_generators()) + 3 + 2 * GU.shape()[1]);
    }

    /// The interval matrices first, so a step they reject never pays for e^{A dt}; false if the
    /// step shrank.
    bool interval_matrices() {
        if (!aux_intmat(A, isu, E, time_step, F, G)) {
            shrink_nonconverged();
            return false;
        }
        Delta = aux_expm(A, E, time_step);
        return true;
    }

    /// The constant input solution; false if a slow sum shrank the step.
    bool constant_input() {
        Pu = u.zeros_like();
        if (isu) {
            const std::optional<Tensor> P = aux_particular(A, u, E, time_step);
            if (!P) {
                shrink_nonconverged();
                return false;
            }
            Pu = *P;
        }
        return true;
    }

    /// The affine solution at the time points.
    void affine_solution() { pass = aux_pass(R0, l_t, ds, isu, Delta, Pu, u, F, G, N, E.sparse_a); }

    /// Whether the affine solution hits a halfspace.
    bool hit() { return affine_hit(); }

    /// The outer distance per step: the larger end point plus curvature and the solution of the
    /// input; false if the input decides the pass.
    bool outer_distances() {
        over_pu.assign(std::size_t(N + 1) * S, 0.0);
        return !is_u || input_solution();
    }

    /// Time intervals whose outer distance is below 0 for every halfspace are verified.
    void verify_intervals() { remove_verified(); }

    /// Verified for every halfspace, else the step shrinks (the horizon too, without input).
    void conclude() {
        if (!all_verified()) {
            if (!aux_shrink(time_step, kShrinkFixed)) {
                finish();
            }
            return;
        }
        res.verified = true;
        finish();
    }

    /// A positive distance of the affine solution at a time point is a hit.
    bool affine_hit() {
        for (int k = 1; k <= N; ++k) {
            for (int s = 0; s < S; ++s) {
                const std::size_t r = std::size_t(k) * S + s;
                const double distance = pass.affine_tp[r];
                if (distance > 0 && required(s, time_step * k) &&
                    falsified(pass.ltg, r, time_step * k, distance)) {
                    return true;
                }
            }
        }
        return false;
    }

    /// The particular solutions of the input set: the inner approximation reaching a halfspace is a
    /// hit; the outer one is returned in over_pu. False if the pass stops: a sum is slow (the step
    /// shrinks) or a hit is found.
    bool input_solution() {
        const std::optional<Tensor> under_g = aux_particular(A, GU, E, time_step);
        if (!under_g) {
            shrink_nonconverged();
            return false;
        }
        const std::optional<Tensor> over_g = aux_over_pu(A, GU, E, time_step);
        if (!over_g) {
            shrink_nonconverged();
            return false;
        }
        if (!fits(2 * (1 + R0.nr_generators()) + 3 + GU.shape()[1] + over_g->shape()[1])) {
            return false;
        }
        // Both sums accumulate over the steps; index k is the solution at t_k.
        std::vector<double> under_pu(std::size_t(N + 1) * S, 0.0);
        const std::vector<double> d_under = pass.LT.matmul(*under_g).abs().sum(-1, true).data();
        const std::vector<double> d_over = pass.LT.matmul(*over_g).abs().sum(-1, true).data();
        for (int k = 1; k <= N; ++k) {
            for (int s = 0; s < S; ++s) {
                const std::size_t r = std::size_t(k) * S + s, prev = r - S;
                under_pu[r] = under_pu[prev] + d_under[prev];
                over_pu[r] = over_pu[prev] + d_over[prev];
            }
        }
        // The inner approximation of the solution at the time points reaches a halfspace.
        for (int k = 0; k <= N; ++k) {
            for (int s = 0; s < S; ++s) {
                const std::size_t r = std::size_t(k) * S + s;
                const double distance = pass.affine_tp[r] + under_pu[r];
                if (distance > 0 && required(s, time_step * k) &&
                    falsified(pass.ltg, r, time_step * k, distance)) {
                    return false;
                }
            }
        }
        return true;
    }

    /// Removes the steps whose outer distance is below 0 from the unverified times; an overflow in
    /// one of them ends the run.
    void remove_verified() {
        std::vector<std::vector<double>> worst(S, std::vector<double>(N));
        bool all_neg = true;
        for (int s = 0; s < S; ++s) {
            for (int k = 0; k < N; ++k) {
                const std::size_t r = std::size_t(k) * S + s, next = r + S;
                const double a = pass.affine_tp[r] + pass.Cbloat[r];
                const double b = pass.affine_tp[next] + pass.Cbloat[r];
                worst[s][k] = lean_maximum(a, b) + over_pu[next];
                if (!(std::isfinite(a) && std::isfinite(b) && std::isfinite(worst[s][k]))) {
                    undecided(kOverflow);
                    return;
                }
                all_neg = all_neg && worst[s][k] < 0;
            }
        }
        for (int s = 0; s < S; ++s) {
            bool spec_neg = true;
            for (double w : worst[s]) {
                spec_neg = spec_neg && w < 0;
            }
            // Without an uncertain input the verified set is cleared only if all are verified.
            if (is_u ? spec_neg : all_neg) {
                unsat[s].clear();
                continue;
            }
            remove_steps(unsat[s], worst[s]);
        }
    }

    /// Removes the steps with a negative distance from the unverified times: exact times, nothing
    /// dropped, so that no part of a short horizon counts as verified without a step for it.
    void remove_steps(ExactIntervals &open, const std::vector<double> &worst) const {
        const ExactTime step(time_step), end(t_final);
        // the last step reaches t_final where N dt misses it by rounding errors
        const double slack = 8 * machine_eps() * t_final;
        ExactTime t0;
        for (int k = 0; k < N; ++k) {
            ExactTime t1 = t0 + step;
            if (k + 1 == N && t1 < end && t_final - t1.nearest() <= slack) {
                t1 = end;
            }
            if (worst[k] < 0) {
                priv_verify_setdiff(open, t0, t1);
            }
            t0 = t1;
        }
    }

    /// Whether no specification has an unverified time left; without an uncertain input the
    /// horizon shrinks to the last unverified time.
    bool all_verified() {
        bool all = true;
        ExactTime last;
        for (const ExactIntervals &iv : unsat) {
            if (!iv.empty()) {
                all = false;
                if (last < iv.back()[1]) {
                    last = iv.back()[1];
                }
            }
        }
        if (all) {
            return true;
        }
        if (!is_u) {
            // the end of a window is no time point: the step that holds it belongs to the horizon
            const bool on_grid = std::all_of(rows.window.begin(), rows.window.end(),
                                             [&](const auto &w) { return w[1] >= horizon; });
            // rounded up: the horizon holds every unverified time
            double last_unsat = last.nearest();
            if (ExactTime(last_unsat) < last) {
                last_unsat = std::nextafter(last_unsat, std::numeric_limits<double>::infinity());
            }
            t_final = on_grid ? last_unsat
                              : std::max(last_unsat, time_step * std::ceil(last_unsat / time_step));
        }
        return false;
    }
};

} // namespace


// ===========================================  MAIN  =========================================== //

// NOLINT(length): one call per step of a pass
VerifyResult priv_verify_ra_support_function(const LinearSys &sys, const Zonotope &R0,
                                             const Zonotope &U, double t_final,
                                             const std::vector<Specification> &specs) {
    // 1. the run: the canonical system, the directions of the support functions, A^i / i!
    SfRun run(sys, R0, U, t_final, specs);
    // 2. the proven algorithm first, for every system
    if (run.proven_run()) {
        return run.res;
    }
    // 3. the loop without a proof, where the growth bound is out of reach; it flushes denormals
    run.start_loop();
    // 4. the initial set may violate a halfspace already
    run.check_initial_set();
    // 5. the step size shrinks until every halfspace holds for the whole horizon or one is hit
    while (!run.decided) {
        // a. the number of steps of the step size
        if (!run.begin_pass()) {
            continue;
        }
        // b. the interval matrices first, so a rejected step never pays for e^{A dt}
        if (!run.interval_matrices()) {
            continue;
        }
        // c. the constant input solution; a slow sum shrinks the step
        if (!run.constant_input()) {
            continue;
        }
        // d. the affine solution at the time points
        run.affine_solution();
        // e. a positive distance is a hit
        if (run.hit()) {
            continue;
        }
        // f. the outer distance per step: the larger end point plus curvature and the solution
        if (!run.outer_distances()) {
            continue;
        }
        // g. time intervals whose outer distance is below 0 for every halfspace are verified
        run.verify_intervals();
        if (run.decided) { // by an overflow
            continue;
        }
        // h. verified for every halfspace, else the step shrinks (the horizon too, without input)
        run.conclude();
    }
    // 6. the verdict, with its statistics
    return run.res;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
