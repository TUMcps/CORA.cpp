// nonlinear_sys - lean::NonlinearSys, lin-adaptive reachability of x' = f(x, u) by CORALean
//
// Syntax:
//           lean::NonlinearSys sys(my_sys);   auto run = sys.reach_adaptive(R0, U, t_final, alg);
//           double v = lean::NonlinearSys::varphi_total_adaptive(alg, varphi, lim, prev, curr);
//
// Operations:
//           reach_adaptive, lin_reach (nonlinearSys.linReach), reach (nonlinearSys.reach) and one
//           method per
//           `nonlinearSys.*Adaptive` op of the oracle: lin_reach_adaptive,
//           lin_reach_adaptive_pass, abstr_err_adaptive, orders_adaptive, and the three tuning
//           formulas optimal_delta_t_adaptive, varphi_total_adaptive, varphi_est_adaptive
//
// Outputs:
//           the oracle's float definitions at a dtype of the unguaranteed ops (nearest)
//
// Scheme:
//           the dynamics go as the tree of the system's expressions; CORALean differentiates it
//
// See also: lean/linear_sys.h, contDynamics/nonlinear_sys/nonlinear_sys.h

// Authors:       Claude Sonnet 5.5
// Written:       10-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/oracle/request.h"

#include <optional>
#include <string>
#include <vector>

namespace cora::lean {
// The results -------------------------------------------------------------------------------------

/// The run of reach_adaptive: the step sizes, the tensor order of every step, the time reached, the
/// set at the end and over every step.
struct AdaptiveRun {
    std::vector<double> steps;
    std::vector<int64_t> tensor_orders;
    double t;
    Zonotope time_point;
    std::vector<Zonotope> time_interval;
};


// The state of a step -----------------------------------------------------------------------------

/// The state lin-adaptive carries from step to step but its set (CORALean's
/// LinReachAdaptiveState): the time exactly, as the text m*2^e; the orders -1 for Inf; the step
/// sizes latest first.
struct AdaptiveStepState {
    int64_t i = 1;
    std::string t = "0*2^0";
    double time_step = 0, finitehorizon = 0, varphi = 0;
    cora::Tensor err_adm_horizon, err_adm_deltatopt;
    int64_t tensor_order = 2, minorder = 0;
    std::vector<int64_t> orders;
    std::vector<bool> zero_width;
    double kappa_deltat = 0, kappa_abstrerr = 0;
    std::vector<double> steps;
};

/// One step of lin-adaptive: the step size, the tensor order, the gain and the horizon, and the
/// sets at its end and over it (unreduced).
struct AdaptiveStepResult {
    double time_step, finitehorizon, varphi;
    int64_t tensor_order;
    Zonotope time_point, time_interval;
};

/// One pass of the error loop: the sets and what the tuning reads of them.
struct AdaptivePassResult {
    Zonotope time_interval, time_point, Rmax;
    cora::Tensor A, xs, true_error, abstrerr;
    std::vector<bool> g_zero;
};

/// One step of alg lin: the sets over the step and at its end.
struct LinReachResult {
    Zonotope time_interval, time_point;
    std::optional<cora::Tensor> abstrerr; ///< the error the next step starts from (the loop only)
};

/// One step of alg lin from a polynomial zonotope: the sets over the step and at its end, with
/// the identifiers of their factors, and the error the next step starts from.
struct PolyLinReachResult {
    PolyZonotope time_interval, time_point;
    cora::Tensor abstrerr;
};

/// VerrorDyn and its true error (the largest magnitude of its box).
struct AbstrErrResult {
    Zonotope V;
    cora::Tensor true_error;
};

/// The run of reach_poly_adaptive: the step sizes, the time reached, the box of the set at the end
/// and of the set over every step (the boxes of the polynomial zonotopes, free in every generator).
struct PolyAdaptiveRun {
    std::vector<double> steps;
    double t;
    cora::Interval time_point;
    std::vector<cora::Interval> time_interval;
};

/// One pass of poly-adaptive: the boxes of its sets and what the tuning reads of them.
struct PolyAdaptivePassResult {
    cora::Interval time_interval, time_point;
    cora::Tensor A, xs, true_error, abstrerr;
    std::vector<bool> g_zero;
};


// The class ---------------------------------------------------------------------------------------

class NonlinearSys {
  public:
    /// The system of sys's expressions.
    explicit NonlinearSys(const cora::NonlinearSys &sys);

    /// CORA's lin-adaptive from R0 with the input set U (none: no input) to t_final, or the first
    /// max_steps steps of it (0: all; they do not depend on max_steps); t is the exact sum of the
    /// steps, rounded to nearest.
    AdaptiveRun reach_adaptive(const Zonotope &R0, const std::optional<Zonotope> &U, double t_final,
                               const alg::LinearizationAdaptive &alg, int max_steps = 0) const;

    /// One step of lin-adaptive to t_final from the set R in the state st
    /// (nonlinearSys.linReachAdaptive).
    AdaptiveStepResult lin_reach_adaptive(const std::optional<Zonotope> &U, const Zonotope &R,
                                          const AdaptiveStepState &st, double t_final,
                                          const alg::LinearizationAdaptive &alg) const;

    /// One step of alg lin from R with the input set U (none: no input) and the options alg; the
    /// loop (alg.error_bound) starts from abstrerr (none: zero) and with_abstrerr asks for its
    /// error.
    std::optional<LinReachResult> lin_reach(const std::optional<Zonotope> &U, const Zonotope &R,
                                            const alg::Linearization &alg,
                                            const std::optional<cora::Tensor> &abstrerr = {},
                                            bool with_abstrerr = false) const;

    /// One step of alg lin from the polynomial zonotope R (nonlinearSys.linReachPoly): CORA's loop
    /// from abstrerr (none: zero), at the closed-form linear step; with `reduce` the sets that
    /// post leaves (reduced to alg.zonotope_order). None if the step or the loop fails.
    std::optional<PolyLinReachResult>
    lin_reach_poly(const std::optional<Zonotope> &U, const PolyZonotope &R,
                   const alg::Linearization &alg, const std::optional<cora::Tensor> &abstrerr = {},
                   bool reduce = false) const;

    /// The windows of alg lin from X0 with the input set U to t_final (nonlinearSys.reach), one per
    /// step of alg.linear_step; none if a step fails.
    std::optional<std::vector<Zonotope>> reach(const Zonotope &X0, const std::optional<Zonotope> &U,
                                               double t_final, const alg::Linearization &alg) const;

    /// One pass at time_step from R with the tensor order 2 or 3 and the admissible error.
    std::optional<AdaptivePassResult>
    lin_reach_adaptive_pass(const std::optional<Zonotope> &U, const Zonotope &R, double time_step,
                            int tensor_order, const cora::Tensor &error_adm,
                            const alg::LinearizationAdaptive &alg) const;

    /// CORA's poly-adaptive from the zonotope R0 (as a polynomial zonotope with E = I) to t_final,
    /// at most max_steps steps.
    PolyAdaptiveRun reach_poly_adaptive(const Zonotope &R0, const std::optional<Zonotope> &U,
                                        double t_final, int max_steps,
                                        const alg::PolynomializationAdaptive &alg,
                                        bool third_order_empty = false) const;

    /// One pass of poly-adaptive at time_step from the zonotope R (as a polynomial zonotope).
    std::optional<PolyAdaptivePassResult>
    lin_reach_poly_adaptive_pass(const std::optional<Zonotope> &U, const Zonotope &R,
                                 double time_step, const cora::Tensor &error_adm,
                                 const alg::PolynomializationAdaptive &alg,
                                 bool third_order_empty = false) const;

    /// VerrorDyn for Rmax around the linearization point xs.
    AbstrErrResult abstr_err_adaptive(const std::optional<Zonotope> &U, const cora::Tensor &xs,
                                      const Zonotope &Rmax, int tensor_order,
                                      double red_factor) const;

    /// The orders q_i of the abstraction error (none: Inf).
    std::vector<std::optional<int64_t>>
    orders_adaptive(const std::optional<Zonotope> &U, const cora::Tensor &A, const cora::Tensor &xs,
                    const std::vector<bool> &zero_width, const std::vector<bool> &g_zero) const;

    /// The tuning formulas, which need no dynamics.
    static double optimal_delta_t_adaptive(const alg::LinearizationAdaptive &alg, double red_factor,
                                           double r_radius, double rerr1, double deltat,
                                           double varphimin, double zeta_p);
    static double varphi_total_adaptive(const alg::LinearizationAdaptive &alg, double varphi,
                                        double varphi_lim, double prev, double curr);
    static double varphi_est_adaptive(const alg::LinearizationAdaptive &alg,
                                      const cora::Tensor &abstrerr_h, const cora::Tensor &abstrerr,
                                      double horizon, double deltat, const std::vector<bool> &mask,
                                      int minorder);

  private:
    /// The members every op on the dynamics reads: n, m, f and p.
    std::vector<Operand> system() const;

    int64_t n_, m_;
    Json f_;
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
