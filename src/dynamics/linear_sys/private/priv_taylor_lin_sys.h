// priv_taylor_lin_sys - cache of the Taylor quantities of a linear system, as CORA's taylorLinSys
//
// Holds what the adaptive algorithms recompute otherwise: the powers of A and their positive and
// negative parts, dt^i / i!, e^{A dt} and the correction matrices F, G per time step size (a step
// size counts as used before if it matches up to 1e-10).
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
//           R - the cached quantities; F and G are empty if their Taylor sums do not converge
//
// See also: priv_verify_ra_support_function, LinearSys::reach

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/global/taylor_lin_sys

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <functional>
#include <optional>
#include <vector>

namespace cora::dynamics {

class TaylorLinSys {
  public:
    explicit TaylorLinSys(Tensor A);

    const Tensor &A() const { return A_; }

    /// A^i for i >= 1, and its positive and negative parts.
    Tensor Apower(int i);
    Tensor Apos(int i);
    Tensor Aneg(int i);

    /// dt^i / i! for i >= 1.
    double dtoverfac(double dt, int i);

    /// e^{A dt}, computed and cached if the step size is new.
    Tensor e_adt(double dt);

    /// e^{A dt} uncached: Tensor::expm of A dt, or the function set_expm gave (the lean backend has
    /// no matrix exponential; its tests pass eigen's in).
    Tensor expm(double dt) const;

    /// [e^{A dt}] by scaling and squaring (priv_exp_squaring), cached: what the steps take instead
    /// of e_adt where encloses(); not_converged if A dt is too large for it.
    sets::Interval e_adt_enclosure(double dt);

    /// Whether the steps enclose e^{A dt}: one matrix on the lean backend, which has no
    /// Tensor::expm, and no function set_expm gave.
    bool encloses() const;
    void set_expm(const std::function<Tensor(double)> &expm);

    /// e^{A dt} if it is cached; insert_e_adt caches a value computed elsewhere.
    std::optional<Tensor> read_e_adt(double dt) const;
    void insert_e_adt(double dt, const Tensor &value);

    /// A^-1, empty if A is singular.
    std::optional<Tensor> Ainv();

    /// The integral of e^{A s} over [0, dt] in closed form, A^-1 (e^{A dt} - I), where a bound of
    /// its error proves it accurate; empty else (a singular or nearly singular A): take the series.
    std::optional<Tensor> closed_integral(double dt);

    /// The correction matrix of the state (Taylor sum to floating-point precision) as an
    /// interval matrix; empty if the sum has not converged after 75 terms.
    std::optional<sets::Interval> F(double dt);

    /// The same for the input.
    std::optional<sets::Interval> G(double dt);

  private:
    struct PerStep {
        double dt;
        std::vector<double> dtoverfac;
        std::optional<Tensor> e_adt;
        std::optional<sets::Interval> F, G, e_box;
    };

    /// The cache entry for dt, created if needed; or null when only reading.
    PerStep &entry(double dt);
    const PerStep *find(double dt) const;

    Tensor A_;
    std::vector<Tensor> Apower_, Apos_, Aneg_;
    std::optional<Tensor> Ainv_;
    bool AinvDone_ = false;
    std::vector<PerStep> steps_;
    std::function<Tensor(double)> expm_;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
