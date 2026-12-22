// priv_taylor_lin_sys - cache of the Taylor quantities of a linear system
//
// The methods of TaylorLinSys, and the correction matrices of priv_correctionMatrixState and
// priv_correctionMatrixInput for an adaptive truncation order: the series stops when a term no
// longer changes the sums in floating-point precision and fails after 75 terms.
//
// Syntax:
//           TaylorLinSys taylor(A);
//           Tensor e_adt = taylor.e_adt(0.1);
//           auto F = taylor.F(0.1);
//
// Inputs:
//           A - system matrix (n, n)
//
// Outputs:
//           e_adt - e^{A dt}, cached per step size
//           F - the correction matrix of the state, empty if its Taylor sum has not converged
//
// See also: priv_verify_ra_support_function, LinearSys::reach

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   16-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: global/classes/taylorLinSys.m
// CORA.cpp: coracpp/global/taylor_lin_sys
// CORALean: ContDynamics/LinearSys/Operations/ReachAdaptiveTuningFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h" // IWYU pragma: keep
#include "cora/sets/interval/interval.h"
#include "dynamics/linear_sys/private/priv_verify.h"

#include <algorithm>
#include <cmath>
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
    steps_.push_back({dt, {}, std::nullopt, std::nullopt, std::nullopt});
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
