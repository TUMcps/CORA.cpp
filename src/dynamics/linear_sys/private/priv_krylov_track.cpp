// priv_krylov_track - one vector of the sound Krylov reach through its restart windows
//
// A vector v gets its restart windows on A (KrylovWindows: the plan is tuning, every window as
// LinearSys.verifyKrylovWindowsFloat forms it). In a window e^{tA} v = nu V psi(t) + e, so the
// outputs C e^{tA} v are P psi + C e with P = nu C V, bracketed from below and above. The iterate
// y_{i+1} = D y_i of the ball (D, r) of e^{H dt} carries the scaled error E_{i+1} = max(E_i,
// (||D|| + r) E_i + r ||y_i|| + gap); a step holds [P] y at both ends with the radii |P| s E, the
// curvature [P] [F] y_i widened by |P| g E, and |C_r| err. Every step of
// LinearSys.step_krylovVector runs at nearest in the order of CORALean; the box of [P] y at the
// end of a step is the one at the start of the next (the same operation on the same operands).
//
// Syntax:
//           KrylovOutputs out = priv_krylov_outputs(C, n);
//           KrylovTrack track(A, v, out, dt, steps, tol, krylov_step, like);
//           const KrylovTrackStep &s = track.next();
//
// Inputs:
//           C - the output matrix (o, n), or none for the identity
//           n - the number of states
//           A - the products with the state matrix
//           v - the vector (host, n): the center or a generator of R0, or a column of B
//           out - the output map C by rows, with the norms of the rows
//           dt - the step size
//           steps - the number of steps
//           tol - the tolerance of a window's error bound (tuning)
//           krylov_step - the growth of a window's order per try (tuning)
//           like - a tensor with the backend, device and dtype of the windows
//
// Outputs:
//           out - the output map
//           s - the vector's step: the boxes at both ends with their radii, the curvature, the
//               window's error, each of the o outputs
//
// See also: priv_krylov_reach.h, priv_krylov_sets.cpp, priv_verify_krylov.cpp
//
// References:
//    [1] M. Althoff. "Reachability analysis of large linear systems with uncertain inputs in the
//        Krylov subspace", IEEE TAC 65(2), 2020, pp. 477-492.

// Authors:       Claude Opus 5.5
// Written:       21-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Maximilian Perschl, Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_krylov.m
// CORALean: ContDynamics/LinearSys/Operations/ReachKrylovSoundFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/threads.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_krylov_reach.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "dynamics/linear_sys/private/priv_verify_krylov.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;

/// Fails where the proven algorithm has no result.
[[noreturn]] void aux_no_result(const std::string &why) {
    CORA_FAIL(
        Error::not_converged,
        "the sound Krylov reach (LinearSys.reachKrylovSoundFloat of CORALean) has no result: " +
            why + "; lower time_step or raise krylov_error");
}


// The output map ----------------------------------------------------------------------------------

/// The nonzero entries of the rows of C (row-major o x n), or of the identity of dimension n.
KrylovOutputs aux_sparse_rows(const std::optional<Tensor> &C, int64_t n) {
    KrylovOutputs out;
    out.n = n;
    out.o = C ? C->shape()[0] : n;
    const Vec data = C ? C->data() : Vec();
    out.row_ptr.push_back(0);
    for (int64_t r = 0; r < out.o; ++r) {
        for (int64_t i = 0; i < n; ++i) {
            const double x = C ? data[size_t(r * n + i)] : (i == r ? 1.0 : 0.0);
            if (x != 0.0) {
                out.col.push_back(i);
                out.val.push_back(x);
            }
        }
        out.row_ptr.push_back(int64_t(out.col.size()));
    }
    return out;
}


/// normUp of row r: the root of the squares of its entries summed from the last.
double aux_row_norm(const KrylovOutputs &C, int64_t r) {
    const int64_t first = C.row_ptr[size_t(r)];
    return std::sqrt(lean_sum(C.row_ptr[size_t(r + 1)] - first, [&](int64_t e) {
        const double m = lean_absolute(C.val[size_t(first + e)]);
        return m * m;
    }));
}


// The constants of a window -----------------------------------------------------------------------

/// LinearSys.step_krylovRowMag: sum_l max(|P_lo|, |P_hi|)_il w_l of every row, from the last.
Vec aux_row_mag(const Vec &P_lo, const Vec &P_hi, int64_t r, int64_t k, const Vec &w) {
    Vec out(static_cast<size_t>(r));
    for (int64_t i = 0; i < r; ++i) {
        out[size_t(i)] = lean_sum(k, [&](int64_t l) {
            const size_t at = size_t(i * k + l);
            return lean_maximum(lean_absolute(P_lo[at]), lean_absolute(P_hi[at])) * w[size_t(l)];
        });
    }
    return out;
}

/// LinearSys.step_krylovRows: P = nu C V from below and above (o, k). The entries of C V are
/// dotDown and dotUp over the nonzeros of the row of C, from the last column.
void aux_rows(const KrylovOutputs &C, const KrylovWindow &W, Vec &P_lo, Vec &P_hi) {
    const int64_t k = W.order, o = C.o;
    P_lo.assign(size_t(o * k), 0.0);
    P_hi.assign(size_t(o * k), 0.0);
    [[maybe_unused]] const int threads =
        threads_for(o, static_cast<long long>(C.val.size()) * k / std::max<int64_t>(o, 1) * 4);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 16) if (threads > 1)
    for (int64_t r = 0; r < o; ++r) {
        Vec down(size_t(k), 0.0), up(size_t(k), 0.0);
        for (int64_t e = C.row_ptr[size_t(r + 1)] - 1; e >= C.row_ptr[size_t(r)]; --e) {
            const double c = C.val[size_t(e)];
            const double *V = &W.V_host[size_t(C.col[size_t(e)] * k)];
            for (int64_t l = 0; l < k; ++l) {
                down[size_t(l)] = c * V[l] + down[size_t(l)];
                up[size_t(l)] = c * V[l] + up[size_t(l)];
            }
        }
        // nu times the box of each entry
        for (int64_t l = 0; l < k; ++l) {
            P_lo[size_t(r * k + l)] = lean_mul_lo(W.norm, W.norm, down[size_t(l)], up[size_t(l)]);
            P_hi[size_t(r * k + l)] = lean_mul_hi(W.norm, W.norm, down[size_t(l)], up[size_t(l)]);
        }
    }
}

/// The constants of the window W at dt; fails where they are not computed.
KrylovWindowConstants aux_constants(const KrylovOutputs &C, const KrylovWindow &W, double dt) {
    KrylovWindowConstants out;
    std::optional<VerifyKrylovSetup> setup = priv_verify_krylov_setup(W, dt);
    if (!setup) {
        aux_no_result("the enclosure of e^{H dt} or of its correction is not computed");
    }
    out.set = std::move(*setup);
    out.k = W.order;
    aux_rows(C, W, out.P_lo, out.P_hi);
    out.mag_s = aux_row_mag(out.P_lo, out.P_hi, C.o, out.k, out.set.s);
    out.mag_g = aux_row_mag(out.P_lo, out.P_hi, C.o, out.k, out.set.g);
    out.err.resize(size_t(C.o));
    for (int64_t r = 0; r < C.o; ++r) {
        out.err[size_t(r)] = C.rows[size_t(r)] * W.error;
    }
    return out;
}


// The step ----------------------------------------------------------------------------------------

/// LinearSys.step_krylovApply: the rows of [P] (r, k) times the box [lo, hi], from below and
/// above, each row summed from the last index. Serial: a step has three of these, a fraction of a
/// millisecond each, and a pool that waits between them costs more than it saves.
void aux_apply(const Vec &P_lo, const Vec &P_hi, int64_t r, int64_t k, const Vec &lo, const Vec &hi,
               Vec &out_lo, Vec &out_hi) {
    out_lo.resize(size_t(r));
    out_hi.resize(size_t(r));
    for (int64_t i = 0; i < r; ++i) {
        const double *a = &P_lo[size_t(i * k)], *b = &P_hi[size_t(i * k)];
        double down = 0.0, up = 0.0;
        for (int64_t l = k - 1; l >= 0; --l) {
            down = lean_mul_lo(a[l], b[l], lo[size_t(l)], hi[size_t(l)]) + down;
            up = lean_mul_hi(a[l], b[l], lo[size_t(l)], hi[size_t(l)]) + up;
        }
        out_lo[size_t(i)] = down;
        out_hi[size_t(i)] = up;
    }
}

/// D y from below and above (mulVecDown, mulVecUp), and the error of the next iterate D y (its
/// upper bound): max(E, (||D|| + r) E + r ||S^-1 y|| + gap), gap the scaled width of D y.
double aux_iterate(const VerifyKrylovSetup &set, const Vec &y, double E, Vec &Dy_lo, Vec &Dy_hi) {
    const auto k = int64_t(y.size());
    const Vec &D = set.D, &s = set.s;
    Dy_lo.resize(size_t(k));
    Dy_hi.resize(size_t(k));
    for (int64_t l = 0; l < k; ++l) {
        Dy_lo[size_t(l)] = lean_sum(k, [&](int64_t j) { return D[size_t(l * k + j)] * y[j]; });
        Dy_hi[size_t(l)] = lean_sum(k, [&](int64_t j) { return D[size_t(l * k + j)] * y[j]; });
    }
    const double ym = lean_max_over(k, [&](int64_t l) { return lean_absolute(y[l]) / s[l]; });
    const double gap =
        lean_max_over(k, [&](int64_t l) { return (Dy_hi[size_t(l)] - Dy_lo[size_t(l)]) / s[l]; });
    return lean_maximum(E, ((set.n_d + set.r_d) * E + set.r_d * ym) + gap);
}

/// The curvature [P] [F] y of the iterate y: [F] y from below and above, then [P] times it.
void aux_curvature(const KrylovWindowConstants &win, const Vec &y, Vec &Fy_lo, Vec &Fy_hi,
                   Vec &K_lo, Vec &K_hi) {
    const int64_t k = win.k;
    Fy_lo.resize(size_t(k));
    Fy_hi.resize(size_t(k));
    for (int64_t l = 0; l < k; ++l) {
        double down = 0.0, up = 0.0;
        for (int64_t j = k - 1; j >= 0; --j) {
            const size_t at = size_t(l * k + j);
            down = lean_mul_lo(win.set.F_lo[at], win.set.F_hi[at], y[j], y[j]) + down;
            up = lean_mul_hi(win.set.F_lo[at], win.set.F_hi[at], y[j], y[j]) + up;
        }
        Fy_lo[size_t(l)] = down;
        Fy_hi[size_t(l)] = up;
    }
    aux_apply(win.P_lo, win.P_hi, int64_t(win.err.size()), k, Fy_lo, Fy_hi, K_lo, K_hi);
}

/// The radii |P| s E and |P| s E2 at both ends, the curvature widened by |P| g E, the window's
/// error.
void aux_radii(const KrylovWindowConstants &win, double E, double E2, KrylovTrackStep &out) {
    for (size_t r = 0; r < win.err.size(); ++r) {
        out.start_err[r] = win.mag_s[r] * E;
        out.stop_err[r] = win.mag_s[r] * E2;
        out.curv_lo[r] = out.curv_lo[r] - win.mag_g[r] * E;
        out.curv_hi[r] = out.curv_hi[r] + win.mag_g[r] * E;
        out.err[r] = win.err[r];
    }
}

/// [P] y at the start of a step: formed in a window's first step (fresh), else the box at the
/// end of the last step, which is [P] of the same iterate.
void aux_start_box(const KrylovWindowConstants &win, const Vec &y, bool fresh,
                   KrylovTrackStep &out) {
    if (fresh) {
        aux_apply(win.P_lo, win.P_hi, int64_t(win.err.size()), win.k, y, y, out.start_lo,
                  out.start_hi);
        return;
    }
    std::swap(out.start_lo, out.stop_lo);
    std::swap(out.start_hi, out.stop_hi);
}

/// The zero step of o outputs: every box and radius +0.
void aux_zero_step(KrylovTrackStep &out, size_t o) {
    for (Vec *x : {&out.start_lo, &out.start_hi, &out.start_err, &out.stop_lo, &out.stop_hi,
                   &out.stop_err, &out.curv_lo, &out.curv_hi, &out.err}) {
        x->assign(o, 0.0);
    }
}

/// The iterate e_1 of order k.
Vec aux_first_iterate(int64_t k) {
    Vec y(static_cast<size_t>(k), 0.0);
    y[0] = 1.0;
    return y;
}

/// Whether every entry of v is zero (le v 0 and le 0 v; NaN is not).
bool aux_is_zero(const Vec &v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return x <= 0.0 && 0.0 <= x; });
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The output map ----------------------------------------------------------------------------------

KrylovOutputs priv_krylov_outputs(const std::optional<Tensor> &C, int64_t n) {
    // 1. the nonzero entries of the rows of C, or of the identity (a zero adds +0 to a sum from +0)
    KrylovOutputs out = aux_sparse_rows(C, n);
    // 2. normUp of each row
    out.rows = priv_krylov_row_norms(out);
    // 3. the map
    return out;
}

Vec priv_krylov_row_norms(const KrylovOutputs &C) {
    // 1. a norm per row
    Vec out(static_cast<size_t>(C.o));
    // 2. the root of the squares of the entries of row r, summed from its last
    for (int64_t r = 0; r < C.o; ++r) {
        out[size_t(r)] = aux_row_norm(C, r);
    }
    // 3. the norms
    return out;
}


// A vector's steps --------------------------------------------------------------------------------

KrylovTrack::KrylovTrack(const HostMatVec &A, std::vector<double> v,
                         std::shared_ptr<const KrylovOutputs> C, double dt, int64_t steps,
                         double tol, int krylov_step, const Tensor &like)
    : C_(std::move(C)), dt_(dt) {
    // 1. the zero step (LinearSys.step_krylovZeroStep), which a zero vector keeps
    aux_zero_step(out_, size_t(C_->o));
    // 2. any other vector gets its restart windows on A
    if (!aux_is_zero(v)) {
        windows_.emplace(A, std::move(v), dt, steps, tol, krylov_step, 15, like,
                         kKrylovReachMaxOrder);
    }
}

const KrylovTrackStep &KrylovTrack::next() {
    // 1. a zero vector: its zero step
    if (!windows_) {
        return out_;
    }
    // 2. the next window where the last one ends
    if (left_ == 0) {
        start_window();
    }
    // 3. the step in the window
    step();
    --left_;
    return out_;
}

void KrylovTrack::start_window() {
    // 1. the next window
    const KrylovWindow W = windows_->next();
    // 2. it must pass the range checks of LinearSys.verifyKrylovWindowsFloat
    if (!windows_->sound()) {
        aux_no_result("a restart window fails a range check");
    }
    // 3. its plan, and its constants: s, D, r, ||D||, [F], g, P = nu C V, |P| s, |P| g, |C_r| err
    plan_.emplace_back(W.order, W.steps);
    win_ = aux_constants(*C_, W, dt_);
    // 4. the iterate e_1 with no error
    y_ = aux_first_iterate(W.order);
    E_ = 0.0;
    // 5. its steps, the box at the start of the first formed anew
    left_ = W.steps;
    fresh_ = true;
}

void KrylovTrack::step() {
    // 1. D y from below and above, and the error of the next iterate
    const double E2 = aux_iterate(win_.set, y_, E_, Dy_lo_, Dy_hi_);
    // 2. the curvature [P] [F] y (widened in step 5)
    aux_curvature(win_, y_, Fy_lo_, Fy_hi_, out_.curv_lo, out_.curv_hi);
    // 3. [P] y at the start: in a window's first step formed, else the end of the last step
    aux_start_box(win_, y_, fresh_, out_);
    // 4. [P] y' at the end, y' = (D y) from above
    aux_apply(win_.P_lo, win_.P_hi, C_->o, win_.k, Dy_hi_, Dy_hi_, out_.stop_lo, out_.stop_hi);
    // 5. the radii of the error at both ends, the curvature widened, the window's error
    aux_radii(win_, E_, E2, out_);
    // 6. the iterate and its error move on
    std::swap(y_, Dy_hi_);
    E_ = E2;
    fresh_ = false;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
