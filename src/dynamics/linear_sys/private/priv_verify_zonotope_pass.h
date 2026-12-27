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

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       19-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_verifyRA_zonotope.m
// CORALean: ContDynamics/LinearSys/Operations/VerifyZonotopePassFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_reach_adaptive_sound.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"

#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

namespace cora::dynamics {
// The specifications and the grid -----------------------------------------------------------------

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

/// A full step's output set and which specifications hold on it.
struct VerifyZonoStep {
    VerifyZono Y;
    std::vector<char> flags;
};


// The pass ----------------------------------------------------------------------------------------

/// Whether S is shown to hold on Z.
bool priv_verify_spec_holds(const VerifyZono &Z, const VerifySpecSet &S);

/// The passes of one verification: the scales and what each step size needs, computed once.
class VerifyZonotopePass : public VerifyZonotopeStepper {
  public:
    using VerifyZonotopeStepper::VerifyZonotopeStepper;

    /// The pass on the grid; none if the enclosures of a step are not computed.
    std::optional<std::vector<std::optional<VerifyZonoStep>>>
    run(const std::vector<VerifySpecSet> &specs, const std::vector<VerifyGridStep> &grid);

    /// Whether the trajectory from x0 + G0 b with the input u = uc + GU beta violates S at t.
    bool witness(const VerifySpecSet &S, double t, const std::vector<double> &b,
                 const std::vector<double> &beta);
};


// The trace ---------------------------------------------------------------------------------------

/// A witness tried: the specification, the time and the coefficients of the initial point and
/// the input.
struct VerifyZonoWitness {
    std::size_t spec = 0;
    double t = 0;
    std::vector<double> b, beta;
};

/// The largest distances of the outer and the inner approximations to the safe sets (go, gi) and
/// the largest and the smallest one to the unsafe sets (fo, fi), each with its step, -1 for none.
struct VerifyZonotopeDistances {
    double go = -std::numeric_limits<double>::infinity(), gi = go, fo = go, fi = -go;
    int ind_go = -1, ind_gi = -1, ind_fo = -1, ind_fi = -1;
};

/// The search after a pass that leaves cells open: the error bound and the refinements by a factor
/// before, the steps, the cells asked for, the distances and the next error bound (0 for none).
struct VerifyZonotopeSearch {
    double error = 0;
    int factors = 0;
    std::vector<AdaptiveSoundStep> steps;
    std::vector<std::vector<CellStretch>> asked;
    VerifyZonotopeDistances distances;
    double next = 0;
};

/// What priv_verify_ra_zonotope computed, for the oracle tests: the specifications as the sound
/// pass checks them, the first error bound, the grids of its passes, the cells still unverified
/// after each pass, the searches, the witnesses it tried and the weight it gave (P empty if none).
struct VerifyZonotopeTrace {
    std::vector<VerifySpecSet> specs;
    double first_error = 0;
    std::vector<std::vector<VerifyGridStep>> passes;
    std::vector<VerifyZonotopeSearch> searches;
    /// per pass and specification, sorted stretches [first, end) of the 2^30 cells of the horizon
    std::vector<std::vector<std::vector<CellStretch>>> open;
    std::vector<VerifyZonoWitness> witnesses;
    LyapunovWeight weight;
    bool speed = false; ///< whether the curvature was bounded from the speed
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
