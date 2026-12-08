// priv_poly_adaptive - the private functions of NonlinearSys reach with alg "poly-adaptive"
//
// Not for callers of the class: reach uses them. CORA's algorithm of Wetzlinger et al. [1] on
// polynomial zonotopes, as CORALean repairs it (reachPolyAdaptiveFloat): the Hessian is read over
// the box of Rmax joined with the linearization point, the errors RallError and VerrorDyn are
// inputs of a window over the whole step, the static error Vstat enters the end set through its
// dependent part and the input through its independent one, the second-order error is the three
// products of the start set and the difference, a set is restructured when its independent part is
// too large, and every reduction boxes an even-exponent generator at its full radius. This is the
// state the steps carry and the functions that update it.
//
// Syntax:
//           ReachSet<PolyZonotope> R = priv_reach_poly_adaptive(sys, problem, alg);
//
// Inputs:
//           see the declarations below
//
// Outputs:
//           R - the sets over and at the end of the steps, and the step times
//
// See also: priv_adaptive.h, reach.cpp
//
// References:
//    [1] M. Wetzlinger, A. Kulmburg, A. Le Penven and M. Althoff. "Adaptive Reachability
//        Algorithms for Nonlinear Systems Using Abstraction Error Analysis", NAHS, 2022.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       12-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA.cpp only: the declarations of the private functions of the poly-adaptive algorithm.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "cora/cont_dynamics/algorithms/polynomialization_adaptive.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "global/exact_time.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {
// The state ---------------------------------------------------------------------------------------

/// What a step hands the next (CORALean's LinReachPolyAdaptiveState, CORA's options): the step
/// number and start time, the sets, the tuning and the orders of the error (-1 for Inf).
struct PolyAdaptiveState {
    /// The state before the first step (linReachPolyAdaptiveInit): at t0 from R0.
    PolyAdaptiveState(const sets::PolyZonotope &R0, int64_t n, double t0)
        : t(ExactTime(t0)), R(R0), Rti(R0), err_adm_horizon(std::size_t(n), 0.0),
          err_adm_deltatopt(std::size_t(n), 0.0), orders(std::size_t(n), -1),
          zero_width(std::size_t(n), 0) {}

    int i = 1;
    ExactTime t; ///< exact, as CORALean's rational time
    sets::PolyZonotope R, Rti;
    double time_step = 0, finitehorizon = 0, varphi = 0;
    Vec err_adm_horizon, err_adm_deltatopt;
    std::vector<int> orders;
    int minorder = 0;
    std::vector<char> zero_width;
    Vec steps; ///< the step sizes, latest first
};

/// One linearization at a fixed step size: the sets with the error and what the tuning reads of it.
struct PolyAdaptivePass {
    sets::PolyZonotope Rti, Rtp;
    Tensor A;
    Vec xs;
    Vec true_error, abstrerr;
    std::vector<char> gzero;
};

/// The static error of a step (CORA's priv_precompStatError_adaptive): Vstat as a polynomial
/// zonotope over the factors of the start set, and Zdelta, the zonotope of the start set with the
/// input.
struct PolyStatic {
    sets::PolyZonotope Vstat;
    sets::Zonotope Zdelta;
};

// The sets (priv_poly_ops.cpp) --------------------------------------------------------------------

/// CORA's reduce(pZ, "adaptive", diagpercent), with CORALean's repair: the generators the rule
/// ranks first are boxed into the independent part, an even-exponent one at its full radius.
sets::PolyZonotope priv_reduce_adaptive_poly(const sets::PolyZonotope &Z, double diagpercent);

/// CORA's aux_reduceOnlyDep: past (order + 1) n dependent generators, all but the order * n longest
/// are boxed into the independent part.
sets::PolyZonotope priv_reduce_only_dep(const sets::PolyZonotope &Z, int order);

/// CORALean's restructure: the independent part is boxed into one generator per coordinate, and
/// those are made dependent (each on a factor of its own).
sets::PolyZonotope priv_restructure(const sets::PolyZonotope &Z);

/// Whether the independent part is too large against the dependent one (approxVolumeRatio with the
/// interval method above ratio): the product of the radii of the box of the independent part
/// exceeds ratio^n times that of the box of the dependent part.
bool priv_volume_ratio_exceeds(const sets::PolyZonotope &Z, double ratio);

/// The generators of the zonotope of Z (even exponents halved), the radius of its box per
/// coordinate.
Vec priv_poly_radius(const sets::PolyZonotope &Z);

/// Z with each independent generator made a dependent one on a factor of its own (CORALean's
/// absorbRounding), so that a quadratic map keeps their products. The identifiers of the new
/// factors are above those of Z and above `above` (those of the sets it is later added to).
sets::PolyZonotope priv_absorb_independent(const sets::PolyZonotope &Z, int64_t above = 0);

/// The sets of CORALean's float layer, each as it lays its columns out (nothing merged, no zero
/// column dropped). priv_poly_lin_comb is linComb: the factors of both sets apart and one fresh
/// one.
sets::PolyZonotope priv_poly_lin_comb(const sets::PolyZonotope &Z1, const sets::PolyZonotope &Z2);

/// [M] Z for an interval matrix (mtimesIntervalMat): mid(M) Z and the box of the residual on the
/// free box of Z as independent generators.
sets::PolyZonotope priv_poly_interval_map(const sets::Interval &M, const sets::PolyZonotope &Z);

/// Z1 + Z2 with the factors of Z2 apart (plus), Z + Z2 as independent generators (ofIndep, plus).
sets::PolyZonotope priv_poly_plus(const sets::PolyZonotope &Z1, const sets::PolyZonotope &Z2);
sets::PolyZonotope priv_poly_plus(const sets::PolyZonotope &Z, const sets::Zonotope &Z2);

/// The sum in which equal factors are the same (exactPlusAlign), the shorter list of factors
/// padded.
sets::PolyZonotope priv_poly_exact_plus(const sets::PolyZonotope &Z1, const sets::PolyZonotope &Z2);


// The errors and the linear steps -----------------------------------------------------------------

/// CORALean's PolyZonotope.quadMap (priv_poly_quad.cpp): the bilinear map of the set with itself
/// after absorbRounding, all (h + 1)^2 pairs of columns apart (the n absorbed zero generators
/// stay). Not CORA's quadMap, which merges (i, j) and (j, i).
sets::PolyZonotope priv_poly_quad_map(const sets::PolyZonotope &Z, const std::vector<Tensor> &Q);

/// The generators and the center shift (zonotopeEven) of the three products with a difference
/// in CORALean's abstrErrPolyAdaptiveFloat; structurally zero generators are left out.
struct SecondOrder {
    Tensor G; // one generator per row
    Vec shift;
};
SecondOrder priv_second_order_error(const sets::Zonotope &Zdelta, const sets::Zonotope &Zdiff,
                                    const std::vector<Tensor> &Q);

/// priv_precompStatError_adaptive for the start set Rdelta (relative to xs) and the input set U.
PolyStatic priv_precomp_stat_error_adaptive(const NonlinearSys &sys, const Vec &xs,
                                            const std::optional<sets::Zonotope> &U,
                                            double red_factor, const sets::PolyZonotope &Rdelta);

/// VerrorDyn of priv_abstractionError_adaptive at "poly", tensor order 3: the three second-order
/// products of Zdelta and the differences Rdiff, and the Hessian remainder over the box of Rmax.
sets::Zonotope
priv_abstr_err_poly_adaptive(const NonlinearSys &sys, const Vec &xs, const sets::Zonotope &Rmax,
                             const sets::Zonotope &Zdelta, const sets::PolyZonotope &Rdiff,
                             const std::optional<sets::Zonotope> &U, double red_factor);


// The linear step ---------------------------------------------------------------------------------

/// CORALean's float matrices of one linear step of length dt (polyWindowFloat, polyPointFloat):
/// the Taylor order, [e^{A dt}] by squaring, [F], the input boxes and the integral of e^{As}.
/// Computed once per linearization, every sum nested to the right as CORALean's sumDown and sumUp.
class PolySeries {
  public:
    /// The matrices of A at dt from the Taylor order taylor_terms (raised until admissible unless
    /// raise is false), none where no order or no number of halvings s < 128 is admissible.
    static std::optional<PolySeries> make(const Tensor &A, double dt, int taylor_terms,
                                          bool raise = true);

    int eta() const noexcept { return eta_; }
    const sets::Interval &e_adt() const noexcept { return e_adt_; }
    const sets::Interval &F() const noexcept { return F_; }
    const sets::Interval &integral() const noexcept { return integral_; }

    /// CORALean's inputSolutionFloat: the sum, from the order 0 up, of the boxes [A^i dt^(i+1) /
    /// (i+1)!] applied to Z, then the remainder box applied to Z. The terms stay apart, since the
    /// input of Z varies in time: a summed matrix bounds only a constant input.
    sets::Zonotope input_solution(const sets::Zonotope &Z) const;

  private:
    PolySeries(int eta, sets::Interval e_adt, sets::Interval F, sets::Interval integral,
               sets::Interval spread, std::vector<sets::Interval> terms)
        : eta_(eta), e_adt_(std::move(e_adt)), F_(std::move(F)), integral_(std::move(integral)),
          spread_(std::move(spread)), terms_(std::move(terms)) {}
    int eta_ = 0;
    sets::Interval e_adt_, F_, integral_, spread_;
    std::vector<sets::Interval> terms_;
};

/// The zonotope [M] Z for an interval matrix (CORALean's Zonotope.mtimesIntervalMat): mid(M) Z and
/// one box generator per coordinate for what the residual M - mid(M) does to the nominal part.
sets::Zonotope priv_interval_map(const sets::Interval &M, const sets::Zonotope &Z);

/// The window over a step and the differences to its start of x' = A x + u, u in V, from X0
/// (CORALean's polyWindowFloat, CORA's initReach_adaptive with a polynomial zonotope): V is
/// time-varying, its center held through hull(0, u), so the window covers every time of the step.
std::pair<sets::PolyZonotope, sets::PolyZonotope> priv_poly_window(const PolySeries &series,
                                                                   const sets::Zonotope &V,
                                                                   const sets::PolyZonotope &X0,
                                                                   double zeta_z);

/// The end set of the step with the input V and the constant input Vs (a polynomial zonotope over
/// the factors of X0; CORALean's polyPointFloat): its dependent part through the integral of e^{As}
/// and exact_plus, its independent part in V.
sets::PolyZonotope priv_poly_point(const PolySeries &series, const sets::Zonotope &V,
                                   const sets::PolyZonotope &X0, const sets::PolyZonotope &Vs,
                                   double zeta_z);

/// One linearization at time_step from R: the error loop from error_adm, then the sets; none where
/// the loop or the linear step fails.
std::optional<PolyAdaptivePass>
priv_lin_reach_poly_adaptive_pass(const NonlinearSys &sys, const std::optional<sets::Zonotope> &U,
                                  const alg::PolynomializationAdaptive &alg, double time_step,
                                  const sets::PolyZonotope &R, const Vec &error_adm);

/// One step of CORA's linReach_adaptive at "poly" from st: the state after it, its sets unreduced.
PolyAdaptiveState priv_lin_reach_poly_adaptive(const NonlinearSys &sys,
                                               const std::optional<sets::Zonotope> &U,
                                               const alg::PolynomializationAdaptive &alg,
                                               bool third_order_empty, double t_final,
                                               const PolyAdaptiveState &st);

/// reach for alg "poly-adaptive".
ReachSet<sets::PolyZonotope>
priv_reach_poly_adaptive(const NonlinearSys &sys, const ReachProblem<sets::PolyZonotope> &problem,
                         const alg::PolynomializationAdaptive &alg);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
