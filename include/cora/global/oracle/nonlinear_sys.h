// nonlinear_sys - lean::NonlinearSys, lin-adaptive reachability of x' = f(x, u) by CORALean
//
// Syntax:
//           lean::NonlinearSys sys(my_sys);
//           auto run = sys.reach_adaptive(R0, U, t_final, alg);
//           double v = lean::NonlinearSys::varphi_total_adaptive(alg, varphi, lim, prev, curr);
//
// Outputs:
//           run - the steps, the time reached and the sets of the adaptive run, computed by the
//             float definitions of the oracle at the dtype of its unguaranteed operations (nearest)
//           v - the total factor varphi of the adaptive linearization
//
// Scheme:
//           the dynamics go as the tree of the system's expressions; CORALean differentiates it
//
// See also: lean/linear_sys.h, contDynamics/nonlinear_sys/nonlinear_sys.h

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       10-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization_adaptive.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization_adaptive.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/json.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::lean {
// The results -------------------------------------------------------------------------------------

/// The run of reach_adaptive: the step sizes, the tensor order of every step, the time reached, the
/// set at the end and over every step.
struct AdaptiveRun {
    /// The step sizes.
    std::vector<double> steps;
    /// The tensor orders of the steps.
    std::vector<int64_t> tensor_orders;
    /// The time reached.
    double t;
    /// The set at the end of the last step.
    Zonotope time_point;
    /// The sets over the steps.
    std::vector<Zonotope> time_interval;
};


// The state of a step -----------------------------------------------------------------------------

/// The state lin-adaptive carries from step to step but its set (CORALean's
/// LinReachAdaptiveState): the time exactly, as the text m*2^e; the orders -1 for Inf; the step
/// sizes latest first.
struct AdaptiveStepState {
    /// The index of the step.
    int64_t i = 1;
    /// The time of the step, as an expression.
    std::string t = "0*2^0";
    /// The time step.
    double time_step = 0;
    /// The finite horizon.
    double finitehorizon = 0;
    /// The factor varphi of the step.
    double varphi = 0;
    /// The admissible error at the horizon.
    cora::Tensor err_adm_horizon;
    /// The admissible error at the optimal step.
    cora::Tensor err_adm_deltatopt;
    /// The order of the tensor.
    int64_t tensor_order = 2;
    /// The smallest order.
    int64_t minorder = 0;
    /// The orders of the steps.
    std::vector<int64_t> orders;
    /// The dimensions whose width is zero.
    std::vector<bool> zero_width;
    /// The error kappa of the step size.
    double kappa_deltat = 0;
    /// The error kappa of the abstraction.
    double kappa_abstrerr = 0;
    /// The step sizes.
    std::vector<double> steps;
};

/// One step of lin-adaptive: the step size, the tensor order, the gain and the horizon, and the
/// sets at its end and over it (unreduced).
struct AdaptiveStepResult {
    /// The time step.
    double time_step;
    /// The finite horizon.
    double finitehorizon;
    /// The factor varphi of the step.
    double varphi;
    /// The order of the tensor.
    int64_t tensor_order;
    /// The set at the end of the step.
    Zonotope time_point;
    /// The set over the step.
    Zonotope time_interval;
};

/// One pass of the error loop: the sets and what the tuning reads of them.
struct AdaptivePassResult {
    /// The set over the step.
    Zonotope time_interval;
    /// The set at the end of the step.
    Zonotope time_point;
    /// The maximal reachable set Rmax.
    Zonotope Rmax;
    /// The matrix A of the linearization.
    cora::Tensor A;
    /// The linearization point xs.
    cora::Tensor xs;
    /// The true linearization error.
    cora::Tensor true_error;
    /// The error of the abstraction.
    cora::Tensor abstrerr;
    /// The dimensions where g is zero.
    std::vector<bool> g_zero;
};

/// One step of alg lin: the sets over the step and at its end.
struct LinReachResult {
    /// The set over the step.
    Zonotope time_interval;
    /// The set at the end of the step.
    Zonotope time_point;
    std::optional<cora::Tensor> abstrerr; ///< the error the next step starts from (the loop only)
};

/// One step of alg lin from a polynomial zonotope: the sets over the step and at its end, with
/// the identifiers of their factors, and the error the next step starts from.
struct PolyLinReachResult {
    /// The polynomial set over the step.
    PolyZonotope time_interval;
    /// The polynomial set at the end of the step.
    PolyZonotope time_point;
    /// The error of the abstraction.
    cora::Tensor abstrerr;
};

/// VerrorDyn and its true error (the largest magnitude of its interval).
struct AbstrErrResult {
    /// The set V of the error.
    Zonotope V;
    /// The true linearization error.
    cora::Tensor true_error;
};

/// The run of reach_poly_adaptive: the step sizes, the time reached, the set at the end and the
/// set over every step.
struct PolyAdaptiveRun {
    /// The step sizes.
    std::vector<double> steps;
    /// The time reached.
    double t;
    /// The set at the end of the last step.
    PolyZonotope time_point;
    /// The sets over the steps.
    std::vector<PolyZonotope> time_interval;
};

/// One pass of poly-adaptive: its sets and what the tuning reads of them.
struct PolyAdaptivePassResult {
    /// The set over the step.
    PolyZonotope time_interval;
    /// The set at the end of the step.
    PolyZonotope time_point;
    /// The matrix A of the linearization.
    cora::Tensor A;
    /// The linearization point xs.
    cora::Tensor xs;
    /// The true linearization error.
    cora::Tensor true_error;
    /// The error of the abstraction.
    cora::Tensor abstrerr;
    /// The dimensions where g is zero.
    std::vector<bool> g_zero;
};


/// The linear step of poly-adaptive from a polynomial zonotope: the window, the differences to its
/// start and, with a static error, the set at the end.
struct PolyWindowResult {
    /// The window over the step.
    PolyZonotope time_interval;
    /// The differences to the start of the step.
    PolyZonotope diff;
    /// The set at the end of the step (with a static error).
    std::optional<PolyZonotope> time_point;
};


// The class ---------------------------------------------------------------------------------------

/// The adaptive linearization reachability of x' = f(x, u), computed by CORALean.
class NonlinearSys {
  public:
    /// The system of sys's expressions.
    explicit NonlinearSys(const cora::dynamics::NonlinearSys &sys);

    /// CORA's lin-adaptive from R0 with the input set U (none: no input) to t_final, or the first
    /// max_steps steps of it (0: all; they do not depend on max_steps); t is the exact sum of the
    /// steps, rounded to nearest.
    AdaptiveRun reach_adaptive(const Zonotope &R0, const std::optional<Zonotope> &U, double t_final,
                               const dynamics::alg::LinearizationAdaptive &alg,
                               int max_steps = 0) const;

    /// One step of lin-adaptive to t_final from the set R in the state st
    /// (nonlinearSys.linReachAdaptive).
    AdaptiveStepResult lin_reach_adaptive(const std::optional<Zonotope> &U, const Zonotope &R,
                                          const AdaptiveStepState &st, double t_final,
                                          const dynamics::alg::LinearizationAdaptive &alg) const;

    /// One step of alg lin from R with the input set U (none: no input) and the options alg; the
    /// loop (alg.error_bound) starts from abstrerr (none: zero) and with_abstrerr asks for its
    /// error.
    std::optional<LinReachResult> lin_reach(const std::optional<Zonotope> &U, const Zonotope &R,
                                            const dynamics::alg::Linearization &alg,
                                            const std::optional<cora::Tensor> &abstrerr = {},
                                            bool with_abstrerr = false) const;

    /// One step of alg lin from the polynomial zonotope R (nonlinearSys.linReachPoly): CORA's loop
    /// from abstrerr (none: zero), at the closed-form linear step; with `reduce` the sets that
    /// post leaves (reduced to alg.zonotope_order). None if the step or the loop fails.
    std::optional<PolyLinReachResult>
    lin_reach_poly(const std::optional<Zonotope> &U, const PolyZonotope &R,
                   const dynamics::alg::Linearization &alg,
                   const std::optional<cora::Tensor> &abstrerr = {}, bool reduce = false) const;

    /// The loop of `steps` steps of alg lin from the polynomial zonotope X0
    /// (nonlinearSys.reachPoly): the first from X0 at error zero and not reduced, every later one
    /// reduced. None if one fails.
    std::optional<std::vector<PolyLinReachResult>>
    reach_poly(const std::optional<Zonotope> &U, const PolyZonotope &X0,
               const dynamics::alg::Linearization &alg, int steps) const;

    /// The windows of alg lin from X0 with the input set U to t_final (nonlinearSys.reach), one per
    /// step of alg.linear_step; none if a step fails.
    std::optional<std::vector<Zonotope>> reach(const Zonotope &X0, const std::optional<Zonotope> &U,
                                               double t_final,
                                               const dynamics::alg::Linearization &alg) const;

    /// One pass at time_step from R with the tensor order 2 or 3 and the admissible error.
    std::optional<AdaptivePassResult>
    lin_reach_adaptive_pass(const std::optional<Zonotope> &U, const Zonotope &R, double time_step,
                            int tensor_order, const cora::Tensor &error_adm,
                            const dynamics::alg::LinearizationAdaptive &alg) const;

    /// CORA's poly-adaptive from the polynomial zonotope R0 to t_final, at most max_steps steps.
    PolyAdaptiveRun reach_poly_adaptive(const PolyZonotope &R0, const std::optional<Zonotope> &U,
                                        double t_final, int max_steps,
                                        const dynamics::alg::PolynomializationAdaptive &alg,
                                        bool third_order_empty = false) const;

    /// One pass of poly-adaptive at time_step from the polynomial zonotope R.
    std::optional<PolyAdaptivePassResult>
    lin_reach_poly_adaptive_pass(const std::optional<Zonotope> &U, const PolyZonotope &R,
                                 double time_step, const cora::Tensor &error_adm,
                                 const dynamics::alg::PolynomializationAdaptive &alg,
                                 bool third_order_empty = false) const;

    /// The window of x' = A x + u, u in V, from X0 over time_step (nonlinearSys.polyWindow), and
    /// the set at the end with the static error Vs if given.
    static PolyWindowResult poly_window(const cora::Tensor &A, double time_step, int taylor_terms,
                                        double red_factor, const Zonotope &V,
                                        const PolyZonotope &X0,
                                        const std::optional<PolyZonotope> &Vs = {});

    /// VerrorDyn for Rmax around the linearization point xs.
    AbstrErrResult abstr_err_adaptive(const std::optional<Zonotope> &U, const cora::Tensor &xs,
                                      const Zonotope &Rmax, int tensor_order,
                                      double red_factor) const;

    /// The orders q_i of the abstraction error (none: Inf).
    std::vector<std::optional<int64_t>>
    orders_adaptive(const std::optional<Zonotope> &U, const cora::Tensor &A, const cora::Tensor &xs,
                    const std::vector<bool> &zero_width, const std::vector<bool> &g_zero) const;

    /// The tuning formulas, which need no dynamics.
    static double optimal_delta_t_adaptive(const dynamics::alg::LinearizationAdaptive &alg,
                                           double red_factor, double r_radius, double rerr1,
                                           double deltat, double varphimin, double zeta_p);

    /// The total factor varphi of the adaptive linearization.
    static double varphi_total_adaptive(const dynamics::alg::LinearizationAdaptive &alg,
                                        double varphi, double varphi_lim, double prev, double curr);

    /// The estimated factor varphi of the adaptive linearization.
    static double varphi_est_adaptive(const dynamics::alg::LinearizationAdaptive &alg,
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
