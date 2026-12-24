// priv_verify_zonotope_step - one sound step of the zonotope reach of a linear system
//
// The step that every sound zonotope reach of x' = A x + B u, y = C x shares, whatever chooses its
// size: the zonotope of the initial set and the constant input carried by e^{A dt} (a ball), a
// product Phi of e^{A t_k}, the generators and the box of the varying input's solution, each with a
// bound of its error in the scales of A and, given a Lyapunov weight, in that weight. What a step
// size needs besides the state is computed once and kept. Bit for bit at nearest on the lean
// backend.
//
// Syntax:
//           VerifyZonotopeStepper stepper(sys);
//           const VerifyZonoStepCache *L = stepper.level(dt, full);
//           auto step = stepper.advance(*L, budget, stepper.initial_state());
//           VerifyZonoSets sets = stepper.output_sets(*L, state, *step);
//
// Inputs:
//           sys - the system, its initial set and its input set on the host
//           dt - step size
//           full - whether the sets over the step are needed
//           budget - 2-norm budget of the reduction of the input's generators
//           state - the state at the start of the step
//
// Outputs:
//           L - the enclosures of the step size, none if one of them is not computed
//           step - the state after the step, the input's share and the set at the end
//           sets - the set over the step, its image in the outputs and that of the set at the end
//
// See also: priv_verify_zonotope_pass, priv_reach_adaptive_sound, priv_reach_standard_sound
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", IEEE TAC, 2023.

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_verifyRA_zonotope.m
// CORALean: ContDynamics/LinearSys/Operations/VerifyZonoLevelFloat.lean
// CORALean: ContDynamics/LinearSys/Operations/VerifyZonoStepFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_verify_correction.h"
#include "dynamics/linear_sys/private/priv_verify_exp_ball.h"

#include <cstdint>
#include <map>
#include <optional>
#include <vector>

namespace cora::dynamics {
// The system and the sets -------------------------------------------------------------------------

/// x' = A x + B u, y = C x from <x0, G0>, u in <uc, GU>, on the host (row-major).
struct VerifyZonoSystem {
    Tensor A;                      ///< (n, n)
    std::vector<double> x0, G0;    ///< (n), (n, m)
    std::vector<double> B, uc, GU; ///< (n, k), (k), (k, p)
    std::vector<double> C;         ///< (q, n)
    int64_t n = 0, m = 0, k = 0, p = 0, q = 0;
};

/// A zonotope <c, G> plus the box of radius r (LinearSys.VerifyZono).
struct VerifyZono {
    std::vector<double> c;
    std::vector<std::vector<double>> G;
    std::vector<double> r;
};


// A step size, a state and a step -----------------------------------------------------------------

/// What a step of size dt needs besides the state (LinearSys.VerifyZonoLevel): the ball of
/// e^{A dt}, the input's solution, G u0, and F for a full step (and G for the curvature from the
/// speed).
struct VerifyZonoStepCache {
    double dt = 0;
    std::optional<VerifyExpBall> ball;
    bool gu_ok = false;
    std::optional<VerifyInputSolution> input;
    std::vector<double> gu_lo, gu_hi;
    std::optional<VerifyCorrection> F, G;
    bool F_done = false;
    std::vector<double> D, vs; ///< the ball's center on the host; sum_i of V_i's row magnitudes
};

/// The state at t_k (LinearSys.VerifyZonoState): the carried zonotope <c, G> (n, m) and its scaled
/// error h, Phi ~ e^{A t_k} and its error phi, the input's generators, box and error.
struct VerifyZonoState {
    std::vector<double> c, G;
    double h = 0;
    std::vector<double> Phi;
    double phi = 0;
    std::vector<std::vector<double>> P;
    std::vector<double> b;
    double rho = 0;
    double beta = 0, psi = 0; ///< the errors of the zonotope and of Phi in the Lyapunov weight
};

/// A step without its sets over the time interval (LinearSys.VerifyZonoStep).
struct VerifyZonoStepResult {
    VerifyZonoState state;                       ///< the state at t_{k+1}
    std::vector<std::vector<double>> share_gens; ///< the input over the step: its first order
    std::vector<double> share_rows;              ///< the box of its later orders and remainder
    VerifyZono stop;                             ///< the set at the end, in the state space
};

/// The sets of a full step: over the step in the state space (Z) and in the outputs (Y), and at
/// the end of the step in the outputs (Ye).
struct VerifyZonoSets {
    VerifyZono Z, Y, Ye;
};


// The steps ---------------------------------------------------------------------------------------

/// The generators P ++ new reduced into the box b
/// within the budget; returns the generators that stay, b holds the box.
std::vector<std::vector<double>>
priv_verify_girard_reduce(std::vector<std::vector<double>> P,
                          const std::vector<std::vector<double>> &added, std::vector<double> &b,
                          double budget);

/// The generators P reduced to at most `count`: the others, those of smallest metric (stable),
/// join the box b.
std::vector<std::vector<double>> priv_verify_order_reduce(std::vector<std::vector<double>> P,
                                                          std::vector<double> &b, int64_t count);

/// The steps of one system: the scales, the input's points, the weight and what each step size
/// needs, computed once.
class VerifyZonotopeStepper {
  public:
    /// The curvature `automatic` is `speed` where the system has a constant input, else `matrix`.
    explicit VerifyZonotopeStepper(VerifyZonoSystem sys,
                                   alg::Curvature curvature = alg::Curvature::automatic);

    const VerifyZonoSystem &system() const { return sys_; }
    /// Whether the curvature of a step is bounded from the speed A x + u0.
    bool speed() const { return speed_; }
    /// The scales of A.
    const std::vector<double> &scales() const { return s_; }
    /// Whether every scale is positive; no step is sound otherwise.
    bool scales_ok() const { return scales_ok_; }
    /// [B GU] (n, p), row-major.
    const std::vector<double> &input_generators() const { return MU_; }

    /// The Lyapunov weight of A (P and L row-major): checked by the certificate check; if
    /// accepted, the errors are also carried in it.
    void set_weight(LyapunovWeight weight);
    /// The weight given (P empty if none), for the oracle tests.
    const LyapunovWeight &weight() const { return weight_; }

    /// The enclosures of the step size dt, computed on first use (F for a full step only); none if
    /// dt is not positive or one of them is not computed, directly or, with substeps, from
    /// substeps of dt.
    const VerifyZonoStepCache *level(double dt, bool full, bool substeps = true);

    /// The state at t = 0: <x0, G0>, Phi = I, no errors, no input.
    VerifyZonoState initial_state() const;

    /// The state at t = 0 of another start set <c, G> of the same system, G (n, any) row-major.
    VerifyZonoState state_of(std::vector<double> c, std::vector<double> G) const;

    /// One step from the state st, the input's generators reduced within the budget; none if it
    /// leaves the range of the weight.
    std::optional<VerifyZonoStepResult> advance(const VerifyZonoStepCache &L, double budget,
                                                const VerifyZonoState &st) const;

    /// The same step, the input's generators of the state handed over as P (st.P is not read).
    std::optional<VerifyZonoStepResult> advance(const VerifyZonoStepCache &L, double budget,
                                                const VerifyZonoState &st,
                                                std::vector<std::vector<double>> P) const;

    /// The set over the step r from the state st, in the state space; L was asked for in full.
    VerifyZono interval_set(const VerifyZonoStepCache &L, const VerifyZonoState &st,
                            const VerifyZonoStepResult &r) const;

    /// The image C Z of a set of the state space in the outputs, its box as generators.
    VerifyZono output(const VerifyZono &Z) const;

    /// The sets of the step r from the state st; L was asked for in full.
    VerifyZonoSets output_sets(const VerifyZonoStepCache &L, const VerifyZonoState &st,
                               const VerifyZonoStepResult &r) const;

  protected:
    /// The powers of A, shared by the enclosures.
    VerifyPowers &powers() { return powers_; }

  private:
    /// The enclosures of a step size for the first time: the ball, the input and G u0.
    void build_level(VerifyZonoStepCache &L);
    void build_curvature(VerifyZonoStepCache &L);
    const VerifyZonoStepCache *substep_level(double dt, bool full);
    std::optional<VerifyZonoStepCache> build_substeps(double dt, bool full);

    VerifyZonoSystem sys_;
    std::vector<double> s_, u0_, MU_; // the scales, [B uc] and [B GU] (n, p)
    bool scales_ok_ = true, has_u_ = false, has_m_ = false, speed_ = false;
    VerifyPowers powers_;
    std::map<double, VerifyZonoStepCache> levels_;
    std::map<std::pair<double, bool>, std::optional<VerifyZonoStepCache>> substeps_;
    LyapunovWeight weight_;
    std::optional<LyapunovCertificate> cert_;
};


// The setup ---------------------------------------------------------------------------------------

/// The system on the host with the initial set R0 and the input set U (without B: no input); C the
/// identity without one.
VerifyZonoSystem priv_verify_zono_system(const LinearSys &sys, const sets::Zonotope &R0,
                                         const sets::Zonotope &U);

/// Gives the stepper a Lyapunov weight of A where the scaled errors could grow by more than e^20
/// over the horizon.
void priv_verify_attach_weight(VerifyZonotopeStepper &stepper, double t_final);

/// Gives the stepper the first Lyapunov weight of priv_lyapunov_propose that the certificate check
/// accepts, none if it accepts none.
void priv_verify_find_weight(VerifyZonotopeStepper &stepper, double horizon);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
