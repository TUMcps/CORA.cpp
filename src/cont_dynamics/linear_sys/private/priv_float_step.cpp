// priv_float_step - the linear step of the nonlinear algorithms, as CORALean's reachFloatInput
//
// CORALean's LinearSys.reachFloatInput and NonlinearSys.oneStepFloat.
//
// See also: priv_float_step.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: CORA's oneStep puts the input curvature in the window; the step follows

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

} // namespace


// ===========================================  MAIN  =========================================== //

// The order ---------------------------------------------------------------------------------------

std::optional<int> priv_float_order(const Tensor &A, double time_step, int taylor_terms) {
    const double nrm =
        priv_float_norm_upper_bound(priv_float_smul(Interval::matrix(A, A), time_step, time_step));
    const int first = std::max(taylor_terms, 2);
    for (int eta = first; eta < first + 4096; ++eta) {
        if (nrm <= double(eta + 2) * 0.5) {
            return eta;
        }
    }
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
    if (const std::optional<int> order = priv_float_order(A, time_step, taylor_terms)) {
        m_ = std::make_unique<Matrices>(A, *order, time_step);
    }
}

FloatStepper::~FloatStepper() = default;
FloatStepper::FloatStepper(FloatStepper &&) noexcept = default;

bool FloatStepper::admissible() const { return m_ != nullptr; }

FloatStep FloatStepper::step(const Tensor &xs, const Zonotope &V, const Zonotope &R,
                             int zonotope_order) const {
    const Series &series = m_->series;
    const int64_t n = m_->n;
    // CORALean's canonical system maps V by B = I and adds c = 0 (-0 becomes 0)
    const Tensor x = aux_vector(xs), zero = x.zeros_like();
    const Zonotope Vi = V.linear_map(m_->eye);
    const Zonotope Vc(Vi.center() + zero, Vi.generators());
    // the input is V's center and V without it; a point has n zero generators (Interval.zonotope)
    const Zonotope u(Vc.center(), zero.zeros_like({n, n})), U(zero, Vc.generators());
    const Zonotope X(R.center() - x, R.generators());
    const Zonotope Pu = series.input_solution(u);
    const Zonotope PuR =
        series.input_solution(priv_lin_comb(Zonotope(zero, zero.zeros_like({n, n})), u));
    const Zonotope PU = series.input_solution(U);
    // H(t_1) = reduce([e^{A dt}] X + Pu), H(tau_0) = hull(X, [e^{A dt}] X) + [F] X + P^R
    const Zonotope e_adt_x = X.linear_map(m_->e_adt);
    const Zonotope Htp = e_adt_x.plus(Pu).reduce(zonotope_order);
    const Zonotope Hti = priv_lin_comb(X, e_adt_x).plus(X.linear_map(m_->F)).plus(PuR);
    const auto back = [&](const Zonotope &Z) { return Zonotope(Z.center() + x, Z.generators()); };
    return FloatStep{back(Hti.plus(PU)), back(Htp.plus(PU))};
}


// The run -----------------------------------------------------------------------------------------

FloatStepper::Run::Run(const FloatStepper *stepper, Zonotope Pu, Zonotope Htp, Zonotope Hti,
                       Zonotope PU, Zonotope X0, int zonotope_order)
    : stepper_(stepper), Pu_(std::move(Pu)), Htp_(std::move(Htp)), Hti_(std::move(Hti)), PU_(PU),
      PUnext_(std::move(PU)), tp_(std::move(X0)), zonotope_order_(zonotope_order) {}

FloatStepper::Run FloatStepper::run(const Zonotope &V, const Zonotope &X0,
                                    int zonotope_order) const {
    const Series &series = m_->series;
    const int64_t n = m_->n;
    // the canonical system again: V mapped by B = I with c = 0, the center split off as u
    const Tensor zero = X0.center().zeros_like();
    const Zonotope Vi = V.linear_map(m_->eye);
    const Zonotope Vc(Vi.center() + zero, Vi.generators());
    const Zonotope u(Vc.center(), zero.zeros_like({n, n})), U(zero, Vc.generators());
    Zonotope Pu = series.input_solution(u);
    const Zonotope PuR =
        series.input_solution(priv_lin_comb(Zonotope(zero, zero.zeros_like({n, n})), u));
    Zonotope PU = series.input_solution(U);
    // H(t_1) = reduce([e^{A dt}] X0 + Pu), H(tau_0) = hull(X0, [e^{A dt}] X0) + [F] X0 + P^R
    const Zonotope e_adt_x = X0.linear_map(m_->e_adt);
    Zonotope Htp = e_adt_x.plus(Pu).reduce(zonotope_order);
    Zonotope Hti = priv_lin_comb(X0, e_adt_x).plus(X0.linear_map(m_->F)).plus(PuR);
    return Run(this, std::move(Pu), std::move(Htp), std::move(Hti), std::move(PU), X0,
               zonotope_order);
}

Zonotope FloatStepper::Run::next() {
    const Interval &e_adt = stepper_->m_->e_adt;
    // the window H(tau_k) + P^R(t_{k+1}) and the set H(t_{k+1}) + P^R(t_{k+1})
    Zonotope window = Hti_.plus(PU_);
    tp_ = Htp_.plus(PU_);
    // the loop state one step on
    PUnext_ = PUnext_.linear_map(e_adt);
    PU_ = PU_.plus(PUnext_).reduce(zonotope_order_);
    Htp_ = Htp_.linear_map(e_adt).plus(Pu_).reduce(zonotope_order_);
    Hti_ = Hti_.linear_map(e_adt).plus(Pu_).reduce(zonotope_order_);
    return window;
}

std::optional<FloatStep> priv_float_one_step(const Tensor &A, const Tensor &xs, const Zonotope &V,
                                             const Zonotope &R, double time_step, int taylor_terms,
                                             int zonotope_order) {
    const FloatStepper stepper(A, time_step, taylor_terms);
    if (!stepper.admissible()) {
        return std::nullopt;
    }
    return stepper.step(xs, V, R, zonotope_order);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
