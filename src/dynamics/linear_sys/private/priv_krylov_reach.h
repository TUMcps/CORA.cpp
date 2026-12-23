// priv_krylov_reach - the steps of the sound Krylov reach: each vector, then the sets
//
// The proven LinearSys.reachKrylovSoundFloat of CORALean, step by step: every vector (the center
// and the generators of R0, the columns of B) follows its restart windows (KrylovWindows, the plan
// its tuning), and in a window P = nu C V is bracketed, the iterate y = D y of the ball (D, r) of
// e^{H dt} carries the scaled error E, and the curvature is [P] [F] y. A step of a vector holds the
// boxes of P y at both ends with the radii of the error, the curvature and the window's error
// (KrylovTrackStep); the sets of a step are formed from those of all vectors (priv_krylov_sets).
// Every rounded operation runs at nearest in the order of CORALean; the error terms are 0 there.
//
// Syntax:
//           KrylovOutputs out = priv_krylov_outputs(C, n);
//           KrylovTrack track(A, v, out, dt, steps, tol, krylov_step, like);
//           const KrylovTrackStep &s = track.next();
//           auto [time_point, time_interval] = sets.next(center, generators, columns);
//
// See also: krylov.cpp, priv_krylov_windows.cpp, priv_verify_krylov.cpp
//
// References:
//    [1] M. Althoff. "Reachability analysis of large linear systems with uncertain inputs in the
//        Krylov subspace", IEEE TAC 65(2), 2020, pp. 477-492.

// Authors:       Claude Opus 5.5
// Written:       21-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the sound Krylov reach of CORALean, where CORA's is not an enclosure in floats
// CORALean: ContDynamics/LinearSys/Operations/ReachKrylovSoundFloat.lean
// CORALean: ContDynamics/LinearSys/Definitions/KrylovTrackStep.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_verify_krylov.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {
// The output map ----------------------------------------------------------------------------------

/// The output map C (o, n) by its nonzero entries per row, and the norms of its rows from above
/// (normUp of C_r: a zero entry adds +0 to a sum from +0, so leaving it out changes no bit).
struct KrylovOutputs {
    int64_t o = 0, n = 0;
    std::vector<int64_t> row_ptr, col;
    std::vector<double> val, rows;
};

/// The output map of the system: C, or the identity of dimension n without one.
KrylovOutputs priv_krylov_outputs(const std::optional<Tensor> &C, int64_t n);

/// The norms of the rows of C from above, for its field `rows`.
std::vector<double> priv_krylov_row_norms(const KrylovOutputs &C);


// A vector's steps --------------------------------------------------------------------------------

/// One vector on one step, its o outputs (LinearSys.KrylovTrackStep): the boxes of P y at the
/// start and at the end with the radii of the iterate's error, the box of the curvature, and the
/// radii |C_r| err of the window's error.
struct KrylovTrackStep {
    std::vector<double> start_lo, start_hi, start_err, stop_lo, stop_hi, stop_err, curv_lo, curv_hi,
        err;
};

/// The constants of a window at dt (LinearSys.step_krylovSetup, step_krylovRows): s, the ball
/// (D, r) of e^{H dt}, ||D||, [F] and g; P = nu C V (o, k) from below and above, its magnitudes
/// |P| s and |P| g per row, and |C_r| err of the window's error.
struct KrylovWindowConstants {
    VerifyKrylovSetup set;
    std::vector<double> P_lo, P_hi, mag_s, mag_g, err;
    int64_t k = 0;
};

/// The steps of a vector through its restart windows (LinearSys.step_krylovVector): zero steps for
/// a zero vector; else each window from e_1 with no error, its constants formed at its start.
class KrylovTrack {
  public:
    KrylovTrack(const HostMatVec &A, std::vector<double> v, std::shared_ptr<const KrylovOutputs> C,
                double dt, int64_t steps, double tol, int krylov_step, const Tensor &like);

    /// The next step; fails with not_converged where the proven algorithm has no result (a window
    /// fails its range checks or its enclosures are not computed).
    const KrylovTrackStep &next();
    /// The plan of the windows so far (order, steps); empty for a zero vector.
    const std::vector<std::pair<int64_t, int64_t>> &plan() const { return plan_; }
    /// Whether a Lyapunov weight was tried for the windows' error.
    bool weighted() const { return windows_ && windows_->certificate().has_value(); }

  private:
    /// The next window and its constants, and the iterate e_1 with no error.
    void start_window();
    /// One step from y with the error E (LinearSys.step_krylovStep): the step, y and E move on.
    void step();

    std::shared_ptr<const KrylovOutputs> C_;
    double dt_;
    std::optional<KrylovWindows> windows_; ///< none for a zero vector
    std::vector<std::pair<int64_t, int64_t>> plan_;
    KrylovTrackStep out_;
    KrylovWindowConstants win_; ///< the current window's constants
    int64_t left_ = 0;          ///< the steps left in the window
    // the iterate and its error, and whether the box of P y is that of the last step's end
    std::vector<double> y_, Dy_lo_, Dy_hi_, Fy_lo_, Fy_hi_;
    double E_ = 0;
    bool fresh_ = true;
};


// The sets ----------------------------------------------------------------------------------------

/// The sets of the steps from the steps of the vectors (LinearSys.step_krylovSets): the input's
/// sums so far, the center c_u and rho_u = sum |G_U| of the input set, the step size and the
/// order.
class KrylovSets {
  public:
    KrylovSets(int64_t o, std::vector<double> c_u, std::vector<double> rho_u, double dt, int order,
               Tensor like);

    /// The set at the end of the step and over it from the steps of the center, the generators
    /// and the columns of B; the input's sums move on.
    std::pair<sets::Zonotope, sets::Zonotope> next(const KrylovTrackStep &rc,
                                                   const std::vector<const KrylovTrackStep *> &rg,
                                                   const std::vector<const KrylovTrackStep *> &rb);

  private:
    int64_t o_;
    std::vector<double> c_u_, rho_u_, I_lo_, I_hi_;
    double dt_;
    int order_;
    Tensor like_;
    std::vector<double> rows_; // the generators on the way to a tensor, +0 between the sets
};


// The tests' hooks --------------------------------------------------------------------------------

/// What alg::Krylov ran, for the oracle test: per vector (the center, the generators, the columns
/// of B) the plan of its windows, the Lyapunov weight P, L, a, growth of A if one was tried, and
/// the exponents of S if it ran in the states S^-1 x (plans and weight are those of S^-1 A S).
struct KrylovReachTrace {
    std::vector<int> scales;
    std::vector<std::vector<std::pair<int64_t, int64_t>>> plans;
    std::vector<double> P, L;
    double a = 0, growth = 0;
    bool weighted = false;
};
void priv_trace_krylov(KrylovReachTrace *trace);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
