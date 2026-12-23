// priv_taylor_lin_sys - cache of the Taylor quantities of a linear system
//
// The methods of TaylorLinSys, and the correction matrices of priv_correctionMatrixState and
// priv_correctionMatrixInput for an adaptive truncation order: the series stops when a term no
// longer changes the sums in floating-point precision and fails after 75 terms.
//
// closed_integral gives M = X (E - I) for the computed X = A^-1 and E = e^{A dt}. Near a singular A
// the rounding of E - I is multiplied by |A^-1|: A = 1e-14, dt = 0.01 gives M = 0 instead of 0.01.
// So M is accepted only if its error is proved small: with rho = |I - X A| < 1 the exact inverse
// has the norm |X| / (1 - rho) at most, and M is off by at most that times |A M - (E - I)|, both
// residuals with the rounding of their own evaluation and that of E (n eps |E|).
//
// Syntax:
//           TaylorLinSys taylor(A);
//           Tensor e_adt = taylor.e_adt(0.1);
//           auto F = taylor.F(0.1);
//           std::optional<Tensor> M = taylor.closed_integral(0.1);
//
// Inputs:
//           A - system matrix (n, n)
//
// Outputs:
//           e_adt - e^{A dt}, cached per step size
//           F - the correction matrix of the state, empty if its Taylor sum has not converged
//           M - the integral of e^{A s} over the step, empty if the closed form is not accurate
//
// See also: priv_verify_ra_support_function, LinearSys::reach

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: global/classes/taylorLinSys.m
// CORA.cpp: coracpp/global/taylor_lin_sys
// CORALean: ContDynamics/LinearSys/Operations/ReachAdaptiveTuningFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h" // IWYU pragma: keep
#include "cora/sets/interval/interval.h"
#include "dynamics/linear_sys/private/priv_closed_form_step.h"
#include "dynamics/linear_sys/private/priv_verify.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kMaxEta = 75; // terms before a Taylor sum counts as diverging

/// Whether a <= b holds for every entry.
bool aux_all_le(const Tensor &a, const Tensor &b) {
    double m = -std::numeric_limits<double>::infinity();
    for (double v : (a - b).max(-1, true).data()) {
        m = std::max(m, v);
    }
    return m <= 0;
}

/// The weight of the i-th Taylor term in the correction matrices: i^(-i/(i-1)) - i^(-1/(i-1)).
double aux_weight(int i) { return std::pow(i, -double(i) / (i - 1)) - std::pow(i, -1.0 / (i - 1)); }

/// The correction matrix: the weighted sums of the positive and negative parts of A^(eta - shift)
/// from eta = 2 until a term no longer changes them (the negative part bounds from above, the
/// weight is negative); empty if that does not happen up to the term `last`.
std::optional<Interval> aux_correction(TaylorLinSys &taylor, double dt, int shift, int last) {
    Tensor sum_pos = taylor.A().zeros_like(), sum_neg = taylor.A().zeros_like();
    for (int eta = 2;; ++eta) {
        const double factor = aux_weight(eta) * taylor.dtoverfac(dt, eta);
        const Tensor add_pos = taylor.Apos(eta - shift) * factor;
        const Tensor add_neg = taylor.Aneg(eta - shift) * factor;
        if (aux_all_le(add_neg, sum_pos * machine_eps()) &&
            aux_all_le(sum_neg * machine_eps(), add_pos)) {
            break;
        }
        if (eta == last) {
            return std::nullopt;
        }
        sum_pos = sum_pos + add_neg;
        sum_neg = sum_neg + add_pos;
    }
    return Interval::matrix(sum_neg, sum_pos);
}


// The closed form of the integral -----------------------------------------------------------------

/// The product of two n x n matrices, row by row.
std::vector<double> aux_product(const std::vector<double> &A, const std::vector<double> &B,
                                std::size_t n) {
    std::vector<double> C(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = 0; k < n; ++k) {
            for (std::size_t j = 0; j < n; ++j) {
                C[i * n + j] += A[i * n + k] * B[k * n + j];
            }
        }
    }
    return C;
}

/// The largest row sum of the absolute entries of the n x n matrix M.
double aux_row_norm(const std::vector<double> &M, std::size_t n) {
    double norm = 0;
    for (std::size_t i = 0; i < n; ++i) {
        double sum = 0;
        for (std::size_t j = 0; j < n; ++j) {
            sum += std::abs(M[i * n + j]);
        }
        // a NaN stays
        norm = sum <= norm ? norm : sum;
    }
    return norm;
}

/// Whether M = X (E - I) is the integral of e^{A s} over the step up to kIntegralError of its
/// norm, by the bound in the docstring of the file; false for a NaN.
bool aux_integral_accurate(const Tensor &A, const Tensor &X, const Tensor &E, const Tensor &M) {
    const auto n = std::size_t(A.size(-1));
    const std::vector<double> a = A.data(), x = X.data(), m = M.data();
    std::vector<double> xa = aux_product(x, a, n), am = aux_product(a, m, n), e = E.data();
    const double norm_a = aux_row_norm(a, n), norm_x = aux_row_norm(x, n),
                 norm_m = aux_row_norm(m, n), norm_e = aux_row_norm(e, n);
    // the residuals X A - I and A M - (E - I)
    for (std::size_t i = 0; i < n; ++i) {
        xa[i * n + i] -= 1.0;
        e[i * n + i] -= 1.0;
    }
    for (std::size_t i = 0; i < n * n; ++i) {
        am[i] -= e[i];
    }
    // the rounding of the products, of the differences and of the exponential
    const double gamma = double(n + 2) * machine_eps(A.dtype());
    const double rho = aux_row_norm(xa, n) + gamma * (norm_x * norm_a + 1.0);
    if (!(rho < 1.0)) {
        return false;
    }
    const double residual = aux_row_norm(am, n) + gamma * (norm_a * norm_m + norm_e + 1.0);
    return norm_x / (1.0 - rho) * residual <= numerics::kIntegralError * norm_m;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Cache -------------------------------------------------------------------------------------------

TaylorLinSys::TaylorLinSys(Tensor A) : A_(std::move(A)) {
    // 1. the first power of A is A
    Apower_.push_back(A_);
}

const TaylorLinSys::PerStep *TaylorLinSys::find(double dt) const {
    // 1. the entry of a step size that matches dt
    for (const PerStep &s : steps_) {
        if (within_tol(s.dt, dt, numerics::kTaylorStepMatch)) {
            return &s;
        }
    }
    // 2. none if the step size is new
    return nullptr;
}

TaylorLinSys::PerStep &TaylorLinSys::entry(double dt) {
    // 1. the entry of a step size that matches dt
    for (PerStep &s : steps_) {
        if (within_tol(s.dt, dt, numerics::kTaylorStepMatch)) {
            return s;
        }
    }
    // 2. a new step size gets an empty entry
    steps_.push_back({dt, {}, std::nullopt, std::nullopt, std::nullopt, std::nullopt});
    // 3. the entry
    return steps_.back();
}

Tensor TaylorLinSys::Apower(int i) {
    // 1. the powers up to i, each from the one before
    while (static_cast<int>(Apower_.size()) < i) {
        Apower_.push_back(Apower_.back().matmul(A_));
    }
    // 2. the power i
    return Apower_[i - 1];
}

// The positive part is cached like the power it belongs to.
Tensor TaylorLinSys::Apos(int i) {
    // 1. the power is computed first
    Apower(i);
    // 2. the cache has a slot for the power i
    if (static_cast<int>(Apos_.size()) < i) {
        Apos_.resize(i);
    }
    // 3. the positive part of the power, if it is new
    if (!Apos_[i - 1].defined()) {
        Apos_[i - 1] = Apower_[i - 1].maximum(0.0);
    }
    // 4. the positive part
    return Apos_[i - 1];
}

Tensor TaylorLinSys::Aneg(int i) {
    // 1. the power is computed first
    Apower(i);
    // 2. the cache has a slot for the power i
    if (static_cast<int>(Aneg_.size()) < i) {
        Aneg_.resize(i);
    }
    // 3. the negative part of the power, if it is new
    if (!Aneg_[i - 1].defined()) {
        Aneg_[i - 1] = Apower_[i - 1].minimum(0.0);
    }
    // 4. the negative part
    return Aneg_[i - 1];
}

// dt^i / i! is built up term by term, as it is used in every Taylor series.
double TaylorLinSys::dtoverfac(double dt, int i) {
    // 1. the terms of the step size
    std::vector<double> &v = entry(dt).dtoverfac;
    // 2. the first term is dt
    if (v.empty()) {
        v.push_back(dt);
    }
    // 3. every further term from the one before
    while (static_cast<int>(v.size()) < i) {
        const int k = static_cast<int>(v.size()) + 1;
        v.push_back(v.back() * dt / k);
    }
    // 4. the term i
    return v[i - 1];
}

Tensor TaylorLinSys::e_adt(double dt) {
    // 1. the entry of the step size
    PerStep &s = entry(dt);
    // 2. the exponential, if it is new
    if (!s.e_adt) {
        s.e_adt = expm(dt);
    }
    // 3. the exponential
    return *s.e_adt;
}

Tensor TaylorLinSys::expm(double dt) const {
    // 1. the exponential that was set, else the backend's
    return expm_ ? expm_(dt) : (A_ * dt).expm();
}

bool TaylorLinSys::encloses() const {
    // 1. the lean backend without an exponential of its own
    return !expm_ && A_.ndim() == 2 && A_.computes_as_lean();
}

Interval TaylorLinSys::e_adt_enclosure(double dt) {
    // 1. the enclosure of a step size computed before
    if (const PerStep *s = find(dt); s && s->e_box) {
        return *s->e_box;
    }
    // 2. the halvings of A dt
    const std::optional<int> halvings = priv_closed_form_halvings(A_, dt);
    // 3. without them there is no enclosure
    if (!halvings) {
        CORA_FAIL(Error::not_converged,
                  "no enclosure of e^{A dt}: the time_step is too large for A");
    }
    // 4. the enclosure on the host
    const auto [lo, hi] = priv_exp_squaring(A_.data(), std::size_t(A_.size(-1)), dt, *halvings);
    // 5. as an interval matrix, kept for the step size
    const Shape shape{A_.size(-1), A_.size(-1)};
    entry(dt).e_box = Interval::matrix(Tensor::like(A_, lo, shape), Tensor::like(A_, hi, shape));
    // 6. the enclosure
    return *entry(dt).e_box;
}

void TaylorLinSys::set_expm(const std::function<Tensor(double)> &expm) {
    // 1. the exponential of every new step size from now on
    expm_ = expm;
}

// A value cached by insert_e_adt (a product of matrices) is read like a computed one.
std::optional<Tensor> TaylorLinSys::read_e_adt(double dt) const {
    // 1. the entry of the step size, if there is one
    const PerStep *s = find(dt);
    // 2. its exponential, if it is cached
    return s ? s->e_adt : std::nullopt;
}

void TaylorLinSys::insert_e_adt(double dt, const Tensor &value) {
    // 1. the value is the exponential of the step size
    entry(dt).e_adt = value;
}

// A^-1 is computed on first use: A may be singular.
std::optional<Tensor> TaylorLinSys::Ainv() {
    // 1. the inverse, if it is new
    if (!AinvDone_) {
        Ainv_ = priv_inverse(A_);
        AinvDone_ = true;
    }
    // 2. the inverse, empty if A is singular
    return Ainv_;
}

std::optional<Tensor> TaylorLinSys::closed_integral(double dt) {
    // 1. the inverse of A; a singular A has no closed form
    const std::optional<Tensor> X = Ainv();
    // 2. none for a singular A, and none where e^{A dt} is only enclosed: the series
    if (!X || encloses()) {
        return std::nullopt;
    }
    // 3. the closed form
    const Tensor E = e_adt(dt);
    const Tensor M = X->matmul(E - A_.eye_like());
    // 4. it is used only where the bound of its error proves it
    return aux_integral_accurate(A_, *X, E, M) ? std::optional<Tensor>(M) : std::nullopt;
}


// Correction matrices -----------------------------------------------------------------------------

std::optional<Interval> TaylorLinSys::F(double dt) {
    // 1. the matrix of a step size computed before
    if (const PerStep *s = find(dt); s && s->F) {
        return s->F;
    }
    // 2. the sums of the powers A^eta, empty if they have not converged after 75 terms
    const std::optional<Interval> sums = aux_correction(*this, dt, 0, kMaxEta);
    // 3. no matrix is kept without convergence
    if (!sums) {
        return std::nullopt;
    }
    // 4. the matrix is kept for the step size
    entry(dt).F = sums;
    // 5. the matrix
    return entry(dt).F;
}

std::optional<Interval> TaylorLinSys::G(double dt) {
    // 1. the matrix of a step size computed before
    if (const PerStep *s = find(dt); s && s->G) {
        return s->G;
    }
    // 2. the sums of the powers A^(eta - 1): one power of A less than those of F
    const std::optional<Interval> sums = aux_correction(*this, dt, 1, kMaxEta + 1);
    // 3. no matrix is kept without convergence
    if (!sums) {
        return std::nullopt;
    }
    // 4. the matrix is kept for the step size
    entry(dt).G = sums;
    // 5. the matrix
    return entry(dt).G;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
