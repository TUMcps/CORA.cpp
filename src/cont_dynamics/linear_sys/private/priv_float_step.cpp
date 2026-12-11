// priv_float_step - the linear step of the nonlinear algorithms with an input set
//
// One step of x' = A (x - x*) + v, v in V, from a set R: the interval-matrix exponential [e^{A
// dt}], the correction matrix [F] and the input solutions P, computed in a fixed order with
// rounding to nearest (the sums nested to the right), and the Taylor order: the first order from
// max(eta, 2) with ||dt A|| <= (eta + 2) / 2. The set of the window is H(tau) + P^R and the set
// at its end H(t_1) + P^R, H(t_1) reduced.
//
// See also: priv_float_step.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: the step of the nonlinear algorithms, without the input curvature in the window
// CORALean: ContDynamics/LinearSys/Operations/ReachFloatInput.lean
// CORALean: ContDynamics/NonlinearSys/Operations/OneStepFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv_float_step.h"
#include "cont_dynamics/linear_sys/private/priv_float_scalars.h"
#include "cont_set/interval/private/priv_matmul.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A point as a vector (n): a column (n, 1) loses its last axis.
Tensor aux_vector(const Tensor &p) { return p.ndim() >= 2 && p.size(-1) == 1 ? p.squeeze(-1) : p; }


// The series -------------------------------------------------------------------------------------

/// The data of a step of length r: the powers of [A] and what the sets of the step are made of.
class Series {
  public:
    Series(const Tensor &A, double r, int eta)
        : r_(r), eta_(eta), point_(Interval::matrix(A, A)), scaled_(priv_float_smul(point_, r, r)),
          remainder_(priv_float_remainder_bound(priv_float_norm_upper_bound(scaled_), eta)),
          spread_(priv_float_symmetric(A, r * remainder_)) {
        powers_.push_back(Interval::matrix(A.eye_like(), A.eye_like()));
        for (int i = 1; i <= eta; ++i) {
            powers_.push_back(priv_matmul(point_, powers_.back()));
        }
        // the box of every order of the input solution, and of the remainder
        for (int i = 0; i <= eta; ++i) {
            const auto [lo, hi] = priv_float_taylor_coeff(r, i + 1);
            terms_.push_back(priv_float_smul(powers_[std::size_t(i)], lo, hi));
        }
    }

    /// [e^{A r}], the Taylor sum of [r A] with the remainder in every entry.
    Interval exp() const {
        Interval P = Interval::matrix(scaled_.inf().eye_like(), scaled_.inf().eye_like());
        Interval S = priv_float_smul(P, 1.0, 1.0);
        for (int k = 0; k < eta_; ++k) {
            P = priv_matmul(scaled_, P);
            const double inv = 1.0 / priv_float_factorial(k + 1);
            S = priv_float_smul(P, inv, inv).plus(S);
        }
        return Interval::matrix(S.inf() - remainder_, S.sup() + remainder_);
    }

    /// [F], the orders 2 to eta each spanning the interval between it and 0, then the remainder.
    Interval correction() const {
        Tensor lo = point_.inf().zeros_like(), hi = lo;
        for (int i = eta_; i >= 2; --i) {
            const double c =
                priv_float_corr_coeff_low_tight(i) * priv_float_taylor_coeff(r_, i).second;
            const Interval T = priv_float_smul(powers_[std::size_t(i)], c, 0.0);
            lo = T.inf().minimum(lo.zeros_like()) + lo;
            hi = T.sup().maximum(hi.zeros_like()) + hi;
        }
        return Interval::matrix(lo - remainder_, hi + remainder_);
    }

    /// The set the input V contributes over one step: the orders 0 to eta, one box each, and the
    /// remainder, added one after the other.
    Zonotope input_solution(const Zonotope &V) const {
        Zonotope S = V.linear_map(terms_[0]);
        for (std::size_t i = 1; i < terms_.size(); ++i) {
            S = S.plus(V.linear_map(terms_[i]));
        }
        return S.plus(V.linear_map(spread_));
    }

  private:
    double r_;
    int eta_;
    Interval point_, scaled_;
    double remainder_;
    std::vector<Interval> powers_, terms_;
    Interval spread_;
};


// The input ---------------------------------------------------------------------------------------

/// The input solutions of a step: of the constant input (Pu, and P^R with the point set in the
/// hull) and of the rest of the input set (PU).
struct Inputs {
    Zonotope Pu, PuR, PU;
};

/// The input solutions of V in the canonical system: V mapped by B = I with c = 0 (-0 becomes 0),
/// its center split off as the constant input u and the rest U (a point has n zero generators).
Inputs aux_inputs(const Series &series, const Zonotope &V, const Tensor &eye, const Tensor &zero,
                  int64_t n) {
    const Zonotope Vi = V.linear_map(eye);
    const Zonotope Vc(Vi.center() + zero, Vi.generators());
    const Zonotope u(Vc.center(), zero.zeros_like({n, n})), U(zero, Vc.generators());
    return {series.input_solution(u),
            series.input_solution(priv_lin_comb(Zonotope(zero, zero.zeros_like({n, n})), u)),
            series.input_solution(U)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The order ---------------------------------------------------------------------------------------

std::optional<int> priv_float_order(const Tensor &A, double time_step, int taylor_terms) {
    // 1. the norm of A dt, bounded from above
    const double nrm =
        priv_float_norm_upper_bound(priv_float_smul(Interval::matrix(A, A), time_step, time_step));
    // 2. the first order the norm admits is searched from the least Taylor order
    const int first = std::max(taylor_terms, 2);
    // 3. the first order with norm <= (order + 2) / 2, within 4096 orders
    for (int eta = first; eta < first + 4096; ++eta) {
        if (nrm <= double(eta + 2) * 0.5) {
            return eta;
        }
    }
    // 4. none within 4096 orders
    return std::nullopt;
}


// The step ----------------------------------------------------------------------------------------

// The matrices of the step: the powers and terms, [e^{A dt}] and [F]
struct FloatStepper::Matrices {
    Matrices(const Tensor &A, int order, double time_step)
        : series(A, time_step, order), e_adt(series.exp()), F(series.correction()), n(A.size(-1)),
          eye(A.eye_like()) {}
    Series series;
    Interval e_adt, F;
    int64_t n;
    Tensor eye;
};

// The order is searched once; without an admissible one there are no matrices
FloatStepper::FloatStepper(const Tensor &A, double time_step, int taylor_terms) {
    // 1. the matrices at the admissible order; without one there are none
    if (const std::optional<int> order = priv_float_order(A, time_step, taylor_terms)) {
        m_ = std::make_unique<Matrices>(A, *order, time_step);
    }
}

FloatStepper::~FloatStepper() = default;
FloatStepper::FloatStepper(FloatStepper &&) noexcept = default;

bool FloatStepper::admissible() const { return m_ != nullptr; }

FloatStep FloatStepper::step(const Tensor &xs, const Zonotope &V, const Zonotope &R,
                             int zonotope_order) const {
    // 1. the point of linearization as a vector, and a zero like it
    const Tensor x = aux_vector(xs), zero = x.zeros_like();
    // 2. the input solutions of the constant input and of the rest of the input set
    const Inputs in = aux_inputs(m_->series, V, m_->eye, zero, m_->n);
    // 3. the start set shifted to the point of linearization
    const Zonotope X(R.center() - x, R.generators());
    // 4. [e^{A dt}] X
    const Zonotope e_adt_x = X.linear_map(m_->e_adt);
    // 5. H(t_1) = reduce([e^{A dt}] X + Pu)
    const Zonotope Htp = e_adt_x.plus(in.Pu).reduce(zonotope_order);
    // 6. H(tau_0) = hull(X, [e^{A dt}] X) + [F] X + P^R
    const Zonotope Hti = priv_lin_comb(X, e_adt_x).plus(X.linear_map(m_->F)).plus(in.PuR);
    // 7. the sets shifted back
    const auto back = [&](const Zonotope &Z) { return Zonotope(Z.center() + x, Z.generators()); };
    // 8. the window and the set at its end, with the input set added
    return FloatStep{back(Hti.plus(in.PU)), back(Htp.plus(in.PU))};
}


// The run -----------------------------------------------------------------------------------------

FloatStepper::Run::Run(const FloatStepper *stepper, Zonotope Pu, Zonotope Htp, Zonotope Hti,
                       Zonotope PU, Zonotope X0, int zonotope_order)
    : stepper_(stepper), Pu_(std::move(Pu)), Htp_(std::move(Htp)), Hti_(std::move(Hti)), PU_(PU),
      PUnext_(std::move(PU)), tp_(std::move(X0)), zonotope_order_(zonotope_order) {}

FloatStepper::Run FloatStepper::run(const Zonotope &V, const Zonotope &X0,
                                    int zonotope_order) const {
    // 1. a zero like the center
    const Tensor zero = X0.center().zeros_like();
    // 2. the input solutions of the constant input and of the rest of the input set
    Inputs in = aux_inputs(m_->series, V, m_->eye, zero, m_->n);
    // 3. [e^{A dt}] X0
    const Zonotope e_adt_x = X0.linear_map(m_->e_adt);
    // 4. H(t_1) = reduce([e^{A dt}] X0 + Pu)
    Zonotope Htp = e_adt_x.plus(in.Pu).reduce(zonotope_order);
    // 5. H(tau_0) = hull(X0, [e^{A dt}] X0) + [F] X0 + P^R
    Zonotope Hti = priv_lin_comb(X0, e_adt_x).plus(X0.linear_map(m_->F)).plus(in.PuR);
    // 6. the run from these sets
    return Run(this, std::move(in.Pu), std::move(Htp), std::move(Hti), std::move(in.PU), X0,
               zonotope_order);
}

Zonotope FloatStepper::Run::next() {
    // 1. the matrix e^{A dt}
    const Interval &e_adt = stepper_->m_->e_adt;
    // 2. the window H(tau_k) + P^R(t_{k+1})
    Zonotope window = Hti_.plus(PU_);
    // 3. the set H(t_{k+1}) + P^R(t_{k+1})
    tp_ = Htp_.plus(PU_);
    // 4. the input solution one step on
    PUnext_ = PUnext_.linear_map(e_adt);
    PU_ = PU_.plus(PUnext_).reduce(zonotope_order_);
    // 5. the affine solutions one step on
    Htp_ = Htp_.linear_map(e_adt).plus(Pu_).reduce(zonotope_order_);
    Hti_ = Hti_.linear_map(e_adt).plus(Pu_).reduce(zonotope_order_);
    // 6. the window
    return window;
}

std::optional<FloatStep> priv_float_one_step(const Tensor &A, const Tensor &xs, const Zonotope &V,
                                             const Zonotope &R, double time_step, int taylor_terms,
                                             int zonotope_order) {
    // 1. the matrices of the step
    const FloatStepper stepper(A, time_step, taylor_terms);
    // 2. none where no Taylor order is admissible
    if (!stepper.admissible()) {
        return std::nullopt;
    }
    // 3. the step from R
    return stepper.step(xs, V, R, zonotope_order);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
