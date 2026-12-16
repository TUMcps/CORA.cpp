// priv_verify_zonotope_pass - one sound pass of verify's zonotope algorithm on a given grid
//
// The outer approximation is computed on the grid of the tuning (the step sizes, the steps
// computed in full, the reduction budgets): e^{A dt} as a ball, e^{A t_k} as a product with a
// scaled error, the input's remainder kept; a full step's output set is checked against the
// specifications (a Farkas certificate for an unsafe set, never a tolerance). A violation is
// shown by one trajectory, enclosed and checked. Bit for bit at nearest on the lean backend. The
// pass is empty if a step's enclosures are not computed.
//
// Syntax:
//           VerifyZonotopePass pass(sys);
//           auto steps = pass.run(specs, grid);
//           bool falsified = pass.witness(spec, t, b, beta);
//
// Inputs:
//           sys - the system, all row-major: its state matrix (n, n), initial set (x0, G0),
//                 input matrix (n, k), input set (uc, GU) and output matrix (q, n)
//           specs - safe and unsafe sets a'y <= b of the outputs
//           grid - the steps: size, computed in full, reduction budget
//           spec - one of the specifications
//           t - the time of the witness
//           b - the coefficients of the initial set (m)
//           beta - the coefficients of the input set (p)
//
// Outputs:
//           steps - per step its output set and flags, none if only propagated
//           falsified - whether the witness violates spec
//
// See also: priv_verify_ra_zonotope.cpp, priv_verify_exp_ball.h, priv_verify_correction.h
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", IEEE TAC, 2023.

// Authors:       Claude Opus 5.5
// Written:       19-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_verifyRA_zonotope.m
// CORALean: ContDynamics/LinearSys/Operations/VerifyZonotopePassFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_verify_correction.h"
#include "dynamics/linear_sys/private/priv_verify_exp_ball.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

namespace cora::dynamics {

// The system, the specifications and the grid -----------------------------------------------------

/// x' = A x + B u, y = C x from <x0, G0>, u in <uc, GU>, on the host (row-major).
struct VerifyZonoSystem {
    Tensor A;                      ///< (n, n)
    std::vector<double> x0, G0;    ///< (n), (n, m)
    std::vector<double> B, uc, GU; ///< (n, k), (k), (k, p)
    std::vector<double> C;         ///< (q, n)
    int64_t n = 0, m = 0, k = 0, p = 0, q = 0;
};

/// The rows a'y <= b of a safe or an unsafe set of the outputs.
struct VerifySpecSet {
    bool safe = true;
    std::vector<std::vector<double>> a;
    std::vector<double> b;
};

/// A step of the grid: its size, whether its output set is computed and checked, the budget of
/// the reduction of the input's generators.
struct VerifyGridStep {
    double dt = 0;
    bool full = true;
    double budget = 0;
};

/// A zonotope <c, G> plus the box of radius r (LinearSys.VerifyZono).
struct VerifyZono {
    std::vector<double> c;
    std::vector<std::vector<double>> G;
    std::vector<double> r;
};

/// A full step's output set and which specifications hold on it.
struct VerifyZonoStep {
    VerifyZono Y;
    std::vector<char> flags;
};


// The pass ----------------------------------------------------------------------------------------

/// Whether S is shown to hold on Z.
bool priv_verify_spec_holds(const VerifyZono &Z, const VerifySpecSet &S);

/// The generators P ++ new reduced into the box b
/// within the budget; returns the generators that stay, b holds the box.
std::vector<std::vector<double>>
priv_verify_girard_reduce(std::vector<std::vector<double>> P,
                          const std::vector<std::vector<double>> &added, std::vector<double> &b,
                          double budget);

/// What a step of size dt needs: the ball of e^{A dt}, the input's solution, G u0, F.
struct VerifyZonoStepCache {
    std::optional<VerifyExpBall> ball;
    bool gu_ok = false;
    std::optional<VerifyInputSolution> input;
    std::vector<double> gu_lo, gu_hi;
    std::optional<VerifyCorrection> F;
    bool F_done = false;
    std::vector<double> D, vs; ///< the ball's center on the host; sum_i of V_i's row magnitudes
};

/// The passes of one verification: the scales and what each step size needs, computed once.
class VerifyZonotopePass {
  public:
    explicit VerifyZonotopePass(VerifyZonoSystem sys);

    /// The pass on the grid; `failed` gets the step whose enclosures are
    /// not computed (the grid's size if the scales are not positive).
    std::optional<std::vector<std::optional<VerifyZonoStep>>>
    run(const std::vector<VerifySpecSet> &specs, const std::vector<VerifyGridStep> &grid,
        std::size_t *failed = nullptr);

    /// Whether the trajectory from x0 + G0 b with the input u = uc + GU beta violates S at t.
    bool witness(const VerifySpecSet &S, double t, const std::vector<double> &b,
                 const std::vector<double> &beta);

    const VerifyZonoSystem &system() const { return sys_; }

    /// The Lyapunov weight P of A (row-major), its factor L of P - aI and a: checked by
    /// the certificate check; if accepted, the errors are also carried in it.
    void set_weight(std::vector<double> P, std::vector<double> L, double a);
    /// The weight given (P empty if none), for the oracle tests.
    const LyapunovWeight &weight() const { return weight_; }

  private:
    using Step = VerifyZonoStepCache;
    /// The cached data of the step size dt, computed on first use (F for a full step only).
    Step &step(double dt, bool full);
    /// The data of the step of the grid, none if its size is not positive or an enclosure is not
    /// computed.
    Step *checked_step(const VerifyGridStep &g);
    /// The data of a step of size dt for the first time: the ball, the input and G u0.
    void build_step(Step &S, double dt);


    VerifyZonoSystem sys_;
    std::vector<double> s_, u0_, MU_; // the scales, [B uc] and [B GU] (n, p)
    bool scales_ok_ = true, has_u_ = false, has_m_ = false;
    VerifyPowers powers_;
    std::map<double, Step> steps_;
    LyapunovWeight weight_;
    std::optional<LyapunovCertificate> cert_;
};


// The trace ---------------------------------------------------------------------------------------

/// A witness tried: the specification, the time and the coefficients of the initial point and
/// the input.
struct VerifyZonoWitness {
    std::size_t spec = 0;
    double t = 0;
    std::vector<double> b, beta;
};

/// What priv_verify_ra_zonotope passed to the sound pass, for the oracle tests: the grids of its
/// passes, the witnesses it tried and the weight it gave (P empty if none).
struct VerifyZonotopeTrace {
    std::vector<std::vector<VerifyGridStep>> passes;
    std::vector<VerifyZonoWitness> witnesses;
    LyapunovWeight weight;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
