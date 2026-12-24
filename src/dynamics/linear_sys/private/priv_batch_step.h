// priv_batch_step - the sound zonotope steps of "standard" on tensors, for batches
//
// The steps of priv_verify_zonotope_step without a budget and the reduction of
// priv_reach_standard_sound, with batches of systems, initial sets and inputs that broadcast. The
// operations are those of the host code in the same order: on the lean backend a single system has
// its bits, and so has every member of a batch. What a member chooses for itself (the orders of the
// series, the curvature, the weight, the generators that leave) is a mask or an index per member.
// The members share the number of generators: one that joined the box in some members only stays in
// those as a zero generator, which never counts as kept in the reduction.
//
// Syntax:
//           BatchStepper stepper(system, time_step, curvature, count);
//           stepper.find_weights(t_final);
//           BatchStepSets sets = stepper.next();
//           std::string which = priv_batch_members(stepper.failed());
//
// Inputs:
//           system - A, the initial zonotope and the input in the state space
//           time_step - step size, positive
//           curvature - whether the speed A x + u bounds the curvature
//           count - the generators of the varying input that a state keeps
//           t_final - the horizon, for the choice of a Lyapunov weight only
//
// Outputs:
//           sets - the zonotopes over the step and at its end, the box of the errors as the last n
//                  generators
//           which - the members whose steps have no enclosure, for a message
//
// See also: priv_batch_series, priv_reach_standard_sound, priv_verify_zonotope_step

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's steps are those of priv_reach_standard, not proven
// CORA.cpp: coracpp/linearSys/reach_standard_sound
// CORALean: ContDynamics/LinearSys/Operations/ReachStandardSoundFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_batch_series.h"
#include "dynamics/linear_sys/private/priv_krylov.h"

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cora::dynamics {
// The system and the sets -------------------------------------------------------------------------

/// x' = A x + u from <c, G>, u in <u0, M>; the leading axes broadcast. Generators are rows.
struct BatchStepSystem {
    Tensor A;     ///< (..., n, n)
    Tensor c, G;  ///< (..., n), (..., m, n)
    Tensor u0, M; ///< (..., n), (..., p, n)
};

/// The sets of a step: over it and at its end.
struct BatchStepSets {
    sets::Zonotope interval, point;
};


// The enclosures ----------------------------------------------------------------------------------

/// The enclosures over one step for every member, or none: `failed` is 1 for a member that is
/// refused, whose values mean nothing; the others are as without it.
struct BatchLevel {
    Tensor s;             ///< (..., n, 1) the scales, in double precision
    BatchBall ball;       ///< e^{A dt}
    BatchInput input;     ///< the input's solution
    BatchCorrection F, G; ///< of the states and the inputs; G undefined where no member needs it
    Tensor pushed;        ///< (..., 1, 1), 1 with a constant input
    Tensor speed;         ///< (..., 1, 1), 1 where the speed A x + u0 bounds the curvature
    Tensor failed;        ///< (..., 1, 1)
};

/// The enclosures over a step. This is the only place that computes or refuses them, so another way
/// to enclose the refused members belongs here.
BatchLevel priv_batch_level(const BatchStepSystem &system, double dt, alg::Curvature curvature);


// The reduction -----------------------------------------------------------------------------------

/// The generators of the varying input's solution, those that left as zeros of metric -inf.
struct BatchGenerators {
    Tensor rows;   ///< (..., g, n), undefined without one
    Tensor metric; ///< (..., g), the sum of the magnitudes but the largest
    double least = std::numeric_limits<double>::infinity(); ///< at most the metrics of the others

    /// The number of generators, those that left in some members included.
    int64_t size() const { return rows.defined() ? rows.size(-2) : 0; }
};

/// Appends the new generators (..., p, n) as priv_verify_girard_reduce without a budget: those
/// along an axis join the box b (..., 1, n), and so do those whose other entries are too small to
/// square.
void priv_batch_append(BatchGenerators &P, const Tensor &added, Tensor &b);

/// Reduces every member to at most `count` as priv_verify_order_reduce: those of smallest metric
/// join the box b.
void priv_batch_limit(BatchGenerators &P, int64_t count, Tensor &b);


// What a step needs -------------------------------------------------------------------------------

// Of each one per system, the matrices transposed, as the generators are rows.

/// The ball of e^{A dt} and the scales.
struct BatchCarry {
    Tensor s;                   ///< (..., n, 1), a choice (priv_batch_exact)
    Tensor scale, scale_column; ///< the same as (..., 1, n) and (..., n, 1) with the sets
    Tensor DT;                  ///< (..., n, n)
    Tensor r, norm;             ///< (..., 1, 1), the radius and a bound of the norm of e^{A dt}
};

/// The input over a step.
struct BatchDrift {
    Tensor rows; ///< (..., 1 + m + n, n), what the constant input adds to the rows of the state
    Tensor gap;  ///< (..., 1, 1), the scaled error of that
    Tensor V;    ///< (..., orders p, n), the orders of the varying input, the last one first
    Tensor V_lo; ///< (..., p, n), the lower ends of the first order where V has the upper ones
    int64_t orders = 0, p = 0;
    Tensor rho;   ///< (..., 1, n), their remainder
    Tensor grown; ///< (..., 1, 1), the scaled size of the varying input's solution
};

/// The curvature over a step: F for the state x, G for the speed A x + u0.
struct BatchBend {
    Tensor F, F_radius, gamma;  ///< gamma (..., 1, 1) bounds the norm of (1 - lambda) I + F
    Tensor G, G_radius, AT, u0; ///< u0 (..., 1 + m, n) with zeros for the generators
    Tensor box_lo, box_hi;      ///< (..., 1, n), the box of G u0 where F bends the state
    Tensor speed;               ///< (..., 1, 1), 1 where the speed bounds the curvature
    bool some_speed = false, all_speed = false, some_box = false;
};

/// The errors in a Lyapunov weight: e^{rate dt}, the factors into the weight and back.
struct BatchWeight {
    bool used = false;
    Tensor growth, enter, back; ///< (..., 1, 1)
};

/// The state at t_k: the rows c, G and Phi' of Phi = e^{A t_k}, and the errors.
struct BatchState {
    Tensor rows;       ///< (..., 1 + m + n, n)
    Tensor h, phi;     ///< (..., 1, 1), the scaled errors of the zonotope and of Phi
    Tensor beta, psi;  ///< the same in the weight
    Tensor b, rho;     ///< (..., 1, n) and (..., 1, 1), the varying input's box and scaled error
    BatchGenerators P; ///< its generators
};


// The steps ---------------------------------------------------------------------------------------

/// The steps of a batch.
class BatchStepper {
  public:
    BatchStepper(const BatchStepSystem &system, double time_step, alg::Curvature curvature,
                 int64_t count);

    /// (..., 1, 1), 1 for a member whose steps have no enclosure: a series does not stop, or the
    /// step is out of the range of the weight.
    const Tensor &failed() const { return failed_; }

    /// The axes of the batch, those of the systems, the initial sets and the inputs broadcast.
    Shape batch() const;

    /// Gives every system the Lyapunov weight of priv_verify_attach_weight, if it needs one. The
    /// search is a loop over the systems whose errors grow: a choice, for which any weight that the
    /// certificate check accepts is sound.
    void find_weights(double t_final);

    /// Gives every system (in order) the weight, none where P is empty or the check refuses it.
    void set_weights(const std::vector<LyapunovWeight> &weights);

    /// Advances one step. The sets may have entries that are not finite after an overflow.
    BatchStepSets next();

  private:
    Tensor A_, I_, failed_;
    double dt_;
    int64_t count_;
    BatchCarry carry_;
    BatchDrift drift_;
    BatchBend bend_;
    BatchWeight weight_;
    BatchState state_;
};


// The members -------------------------------------------------------------------------------------

/// The members of the mask (..., 1, 1) that are not zero, for a message: "" without a batch, else
/// " (member 3 of the batch)", with an index per axis; the first ones of many.
std::string priv_batch_members(const Tensor &mask);

/// What is wrong with the sets if an entry is not finite, with the members; "" if all are.
std::string priv_batch_not_finite(const BatchStepSets &sets);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
