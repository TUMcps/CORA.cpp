// priv_closed_form_step - CORA's oneStep in closed form, as CORALean's oneStepClosedFormFloat
//
// One step of x' = A x + u, u in U + u0, from a set X: the sets at its end (Rtp) and over it (Rti)
// of CORA's oneStep, with the matrix exponential, the correction matrices [F] and [G] and the
// input solutions as interval matrices. [F], [G] and the input solutions carry the entrywise
// remainder W, the enclosure of e^{|A| dt} at the order eta_e + 8 less its series at the
// admissible order eta_e >= eta that every sum runs to (CORALean !917); [e^{A dt}] is the
// order-16 enclosure at A dt / 2^s squared s times (s from priv_closed_form_halvings), tight also
// for a stiff A. The order and the rounding are those of CORALean's float definition (a Taylor sum
// with the newest term added to the running sum, powers by left multiplication, sums nested to the
// right); the matrices are computed once per system and step size, the steps of one linearization
// differ in the input and the start set only. The stepper is not admissible when no order below eta
// + 4096 encloses e^{|A| dt}, or no s < 128 halves A dt to a norm of at most 1/2.
//
// CORALean's float definition (LinearSys.oneStepClosedFormFloat).
//
// Syntax:
//           const ClosedFormStepper stepper(A, time_step, taylor_terms);
//           auto S = stepper.step(X, U, u);
//
// Inputs:
//           A - state matrix (n, n)
//           time_step - step size
//           taylor_terms - order of the series eta (raised to the admissible order eta_e)
//           X - start set
//           U - time-varying input set that holds 0 (a caller moves its center into u), else the
//               set over the step does not hold the earlier times
//           u - constant input (n, 1)
//
// Outputs:
//           S - time_point (Rtp) and time_interval (Rti)
//
// See also: priv_float_step.h (the step of reachFloatInput), LinearSys::one_step

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/oneStep.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {

/// The sets of a closed-form step: at its end and over it.
struct ClosedFormStep {
    sets::Zonotope time_point, time_interval;
};

/// The first order from taylor_terms (within 4096) with ||dt |A|||, bounded as CORALean's
/// normUpperBound, at most (order + 2) / 2; none if there is none.
std::optional<int> priv_closed_form_order(const Tensor &A, double time_step, int taylor_terms);

/// The order of the step of a NonlinDASys: priv_closed_form_order raised until the tail of the
/// series of e^{||dt |A|||} is at most 1e-2 min(||dt |A|||, 1). There only: DAEs in per-unit form
/// are large and stiff, and at the admissible order the tail is too wide (TSPS25).
std::optional<int> priv_dae_step_order(const Tensor &A, double time_step, int taylor_terms);

/// The first count s below 128 with ||dt A / 2^s||, bounded as CORALean's normUpperBound, at most
/// 1/2 (LinearSys.halvingsFloat); none if there is none.
std::optional<int> priv_closed_form_halvings(const Tensor &A, double time_step);

/// [e^{a r}] of the host matrix a (n, n), LinearSys.expSquaringFloat: the Taylor enclosure of order
/// 16 at a r / 2^s, squared s times; the lower and the upper ends.
std::pair<std::vector<double>, std::vector<double>>
priv_exp_squaring(const std::vector<double> &a, std::size_t n, double r, int halvings);

/// The entrywise remainder and corrections of CORALean's float definition at the admissible order.
struct EntrywiseCorrections {
    int order;           ///< eta_e: the first order from taylor_terms that admits the enclosure
    Tensor W;            ///< |e^{|A| dt} - series| bound, entry by entry
    sets::Interval F, G; ///< the state and the constant-input correction, widened by W and dt W
};

/// MatExp.expRemainderEntrywise, intervalCorrectionMatrixEntrywise and
/// intervalConstCorrectionMatrixEntrywise of the point matrix A; none without an admissible order.
std::optional<EntrywiseCorrections> priv_entrywise_corrections(const Tensor &A, double time_step,
                                                               int taylor_terms);

/// LinearSys.taylorMatricesFloat: CORA's taylorMatrices at the order taylor_terms, e^{|A| dt} of
/// the remainder W by scaling and squaring (the halvings of |A| dt); none without halvings.
std::optional<EntrywiseCorrections> priv_squaring_corrections(const Tensor &A, double time_step,
                                                              int taylor_terms);

/// The remainder W >= e^{|A| dt} - sum_{i <= taylor_terms} (|A| dt)^i / i! of the (n, n) matrix A
/// alone (LinearSys.expRemainderSquaringFloat at the halvings of |A| dt); none without halvings.
std::optional<Tensor> priv_squaring_remainder(const Tensor &A, double time_step, int taylor_terms);

/// priv_squaring_corrections, or priv_entrywise_corrections where it is asked for
/// (CORACPP_TAYLOR=entrywise), for an (n, n) matrix without gradient whose matrices are all
/// finite; none otherwise (CORA's expm path computes them). The last results are kept.
std::optional<EntrywiseCorrections> priv_taylor_corrections(const Tensor &A, double time_step,
                                                            int taylor_terms);

/// The matrices of the closed-form step of one system and step size.
class ClosedFormStepper {
  public:
    /// The matrices for A, time_step and taylor_terms; admissible() is false without an order.
    ClosedFormStepper(const Tensor &A, double time_step, int taylor_terms);
    ~ClosedFormStepper();
    ClosedFormStepper(ClosedFormStepper &&) noexcept;
    bool admissible() const;
    /// The order eta_e of the series; 0 if not admissible.
    int order() const;
    /// One step from X under the input set U and the constant input u (n, 1).
    ClosedFormStep step(const sets::Zonotope &X, const sets::Zonotope &U, const Tensor &u) const;

    /// The matrices of the step, [e^{A dt}], [F] and [G], and the solution of the input set V
    /// (CORALean's inputSolutionEntrywiseFloat): what a step from a polynomial zonotope is made of.
    const sets::Interval &e_adt() const;
    const sets::Interval &F() const;
    const sets::Interval &G() const;
    sets::Zonotope input_solution(const sets::Zonotope &V) const;

  private:
    struct Matrices;
    std::unique_ptr<Matrices> m_;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
