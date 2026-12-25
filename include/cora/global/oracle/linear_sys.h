// linear_sys - lean::LinearSys, the reachability of x' = A x + B u computed by CORALean
//
// Syntax:
//           lean::LinearSys sys(A, B);
//           auto R = sys.reach(X0, t_final, alg::Standard{...});
//           lean::Zonotope Z = sys.homogeneous_solution(X, time_step, taylor_terms);
//
// Outputs:
//           R - the reachable sets, lean zonotopes whose nominal part and error interval together
//             enclose the real result
//           Z - the homogeneous solution as a lean zonotope with its error interval
//
// Scheme:
//           CORALean's sound float definitions; the error terms are tuned bounds of their own,
//           so they differ from CORA's (the nominal parts agree where no error term enters)
//
// See also: lean/zonotope.h, contDynamics/linear_sys/linear_sys.h

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   16-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"

#include <array>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {
// The results -------------------------------------------------------------------------------------

/// The reachable sets of a linear system: at the end of the steps and over them.
struct ReachSet {
    /// The sets at the end of the steps.
    std::vector<Zonotope> time_point;
    /// The sets over the steps.
    std::vector<Zonotope> time_interval;
};

/// A step: the set at its end and over it.
struct Step {
    /// The set at the end of the step.
    Zonotope time_point;
    /// The set over the step.
    Zonotope time_interval;
};

/// canonical_form: the centered input set in the state space and the constant input as an interval.
struct CanonicalForm {
    /// The input set U.
    Zonotope U;
    /// The input interval u.
    Interval u;
};

/// taylor_matrices: the entrywise remainder W and the corrections F, G of CORA's taylorMatrices at
/// the admissible order eta_e (MatExp.expRemainderEntrywise, intervalCorrectionMatrixEntrywise,
/// intervalConstCorrectionMatrixEntrywise).
struct TaylorMatrices {
    /// The order of the Taylor expansion.
    int64_t order;
    /// The matrix W of the window.
    Tensor W;
    /// The interval F of the error of the state.
    Interval F;
    /// The interval G of the error of the input.
    Interval G;
};

/// verify_correction: the balancing scales of A and the interval matrices F, G of the support
/// function algorithm of verify with the orders their sums stopped at (empty where none).
struct VerifyCorrection {
    /// The scales of the windows.
    Tensor scales;
    /// The order and interval of the error F, if there is one.
    std::optional<std::pair<int64_t, Interval>> F;
    /// The order and interval of the error G, if there is one.
    std::optional<std::pair<int64_t, Interval>> G;
};

/// exp_ball: CORALean's MatExp.expBallFloat at the scales of MatExp.balanceScalesFloat, the
/// matrix D and the balanced radius r of e^{A dt} (empty where none).
struct VerifyExpBall {
    /// The matrix D of the ellipsoid of the bound.
    Tensor D;
    /// The radius r of the bound.
    double r;
};

/// energy_growth: CORALean's MatExp.energyWeightFloat of A at the rate 1 / t_final (P, empty if A
/// has not the form) and MatExp.energyGrowthFloat's factor kappa at the balancing scales of A
/// (empty if the weight is not accepted).
struct VerifyEnergyGrowth {
    /// The matrix P of the Lyapunov function, if there is one.
    std::optional<Tensor> P;
    /// The condition number kappa of P, if there is one.
    std::optional<double> kappa;
};

/// A pass of verify_support_func as CORALean records it (the reply's `trace`): the matrices have
/// one row per step, `E` and `up` one per time point; a falsifying pass lists the steps up to the
/// falsification. All from r_d on only if the pass ran (`ran`).
struct VerifySupportPass {
    /// The step size of the pass.
    double time_step = 0;
    /// The number of steps up to the final time.
    int64_t num_steps = 0;
    /// The verdict of the pass, as the oracle writes it.
    std::string outcome;
    /// Whether the pass ran over its steps.
    bool ran = false;
    /// The scalars of the pass by the names of the trace.
    double r_d = 0, Y = 0, f = 0, beta_f = 0, beta_w = 0, beta_g = 0, beta_u = 0;
    /// The matrices of the trace.
    cora::Tensor E, up, curv, input_g, cw, cwd, cov, cin, low;
    /// The flags of the trace, one row per step.
    std::vector<std::vector<bool>> flag;
};

/// The witness of a falsification by verify_support_func: the initial point and the constant
/// input, rounded, and whether CORALean's witness check shows the violation at their exact values.
struct VerifySupportWitness {
    /// The initial point.
    std::vector<double> x0;
    /// The input.
    std::vector<double> u;
    /// Whether the violation is proven there.
    bool proven = false;
};

/// verify_support_func: the verdict of CORALean's LinearSys.verifySupportFuncFloat and CORA's
/// statistics; a falsification at the time point fals_step * time_step of halfspace fals_spec.
struct VerifySupportRun {
    /// Whether the specification was verified.
    bool verified = false;
    /// Whether the specification was falsified.
    bool falsified = false;
    /// The number of iterations.
    int64_t iterations = 0;
    /// The number of steps.
    int64_t num_steps = 0;
    /// The time step.
    double time_step = 0;
    /// The step at which the specification was falsified, if it was.
    std::optional<int64_t> fals_step;
    /// The specification that was falsified, if one was.
    std::optional<int64_t> fals_spec;
    /// The passes, if they are asked for.
    std::vector<VerifySupportPass> trace;
    /// The growth bound kappa e^{t mu}, if the values are asked for.
    double kappa = 0, mu = 0;
    /// The witness of a falsification, if the values are asked for.
    std::optional<VerifySupportWitness> witness;
};

/// A candidate for the growth bound of verify_support_func: a rate, and the weight that is checked
/// at it (none: the energy weight of a system in second-order form).
struct VerifyGrowthCandidate {
    /// The rate r of the bound kappa e^{r t}.
    double rate = 0;
    /// The symmetric weight P (n, n).
    std::optional<cora::Tensor> P;
};

/// The passes of verify_support_func: the steps of the first one, and the factor in (0, 1) of the
/// step size after a pass without an answer.
struct VerifyStepGrid {
    /// The number of steps of the first pass.
    int64_t steps = 128;
    /// The factor of the step size.
    double shrink = 0.25;
};

/// A specification of the zonotope verification: the rows A y <= b (A (r, q), b (r, 1)) of a safe
/// or an unsafe set.
struct VerifyZonotopeSpec {
    /// Whether the specification is a safe set, not an unsafe set.
    bool safe = true;
    /// The matrix A of the halfspaces of the specification.
    cora::Tensor A;
    /// The offset b of the halfspaces of the specification.
    cora::Tensor b;
};

/// A step of a grid of the zonotope verification: its size, whether it is computed in full, the
/// budget of the reduction.
struct VerifyZonotopeGridStep {
    /// The time step of the verification.
    double time_step = 0;
    /// Whether the whole time horizon is checked.
    bool full = true;
    /// The budget of time of the verification.
    double budget = 0;
};

/// A full step of verify_zonotope_pass: the output set <c, G> plus the interval r, and the flags.
struct VerifyZonotopeStep {
    /// The center c of the zonotope.
    Tensor c;
    /// The radius r of the interval.
    Tensor r;
    /// The generators G of the zonotope.
    std::vector<Tensor> G;
    /// The flags that mark the generators that are used.
    std::vector<bool> flags;
    /// Per specification and row the support of the set, rounded up, if the values are asked for.
    std::vector<std::vector<double>> support;
};

/// The boxes a witness check computes: the initial point, the input, the output at its time.
struct VerifyWitnessBoxes {
    /// The ends of the boxes of x0, u0 and y.
    std::vector<double> x0_lo, x0_hi, u0_lo, u0_hi, y_lo, y_hi;
};

/// A Lyapunov weight P of A - growth I, the factor L of P - a I and a
/// (Krylov.lyapunovCertificateFloat).
struct VerifyWeight {
    /// The matrix P of the quadratic form.
    cora::Tensor P;
    /// The Cholesky factor L of the quadratic form.
    cora::Tensor L;
    /// The scalar a of the quadratic form.
    double a = 0;
    /// The growth of e^{tA} in the weight, 0 for a stable A.
    double growth = 0;
};


// The proven reach --------------------------------------------------------------------------------

/// What reach_adaptive_sound is asked for.
struct AdaptiveSoundRequest {
    /// The horizon.
    double t_final = 0;
    /// The bound of the error of every set.
    double error = 0;
    /// The finest level N of the grid of 2^N cells.
    int64_t levels = 0;
    /// The stretches of cells where no sets are needed.
    std::vector<std::pair<int64_t, int64_t>> skip;
    /// The largest number of trials.
    int64_t max_trials = 0;
    /// Whether the curvature is bounded from the speed A x + u.
    bool speed = false;
};

/// An output set of the sound reaches: the zonotope <c, G> plus the box of radius r.
struct SoundOutputSet {
    /// The center c of the zonotope.
    Tensor c;
    /// The radius r of the box.
    Tensor r;
    /// The generators G of the zonotope.
    std::vector<Tensor> G;
};

/// A step of reach_adaptive_sound over the cells [start, start + width].
struct AdaptiveSoundStep {
    /// The first cell.
    int64_t start = 0;
    /// The number of cells.
    int64_t width = 0;
    /// The step size.
    double time_step = 0;
    /// The budget of the reduction of the input's generators.
    double budget = 0;
    /// The error of the set over the step.
    double error = 0;
    /// The error of the set at its end.
    double error_end = 0;
    /// The sets over the step and at its end; none where the step is skipped.
    std::optional<std::pair<SoundOutputSet, SoundOutputSet>> sets;
};

/// What reach_standard_sound is asked for.
struct StandardSoundRequest {
    /// The step size.
    double time_step = 0;
    /// The number of steps.
    int64_t steps = 0;
    /// The order of the varying input's solution.
    int64_t zonotope_order = 0;
    /// Whether the curvature is bounded from the speed A x + u.
    bool speed = false;
};

/// A step of reach_standard_sound: the output sets over it and at its end.
struct StandardSoundStep {
    /// The set over the step.
    SoundOutputSet time_interval;
    /// The set at its end.
    SoundOutputSet time_point;
};

/// A witness of verify_zonotope_run: the specification, the time, the coefficients b (m, 1) of the
/// initial point and beta (p, 1) of the constant input.
struct VerifyZonotopeWitness {
    /// The index of the specification.
    int64_t spec = 0;
    /// The time of the direction.
    double t = 0;
    /// The offset b of the direction.
    cora::Tensor b;
    /// The weights beta of the direction.
    cora::Tensor beta;
};

/// A direction of verify_krylov_pass: w (n, 1), the plan of its windows (order, steps), the limit
/// its bound must stay below (strictly, or at most), its group.
struct VerifyKrylovDirection {
    /// The weights w of the directions.
    cora::Tensor w;
    /// The plan: the steps and their numbers of directions.
    std::vector<std::pair<int64_t, int64_t>> plan;
    /// The limit of the number of directions.
    double limit = 0;
    /// Whether the limit is strict.
    bool strict = true;
    /// The group of the directions.
    int64_t group = 0;
};

/// What the oracle computed of a direction: its windows' order, nu and error (none if a window is
/// not computed) and its bounds (none if no enclosure).
struct VerifyKrylovDirectionResult {
    /// One window of the Krylov bound.
    struct Window {
        /// The order of the subspace of the window.
        int64_t order = 0;
        /// The norm nu of the window.
        double nu = 0;
        /// The error of the window.
        double err = 0;
    };
    /// The windows of the bound, if it has them.
    std::optional<std::vector<Window>> windows;
    /// The bounds of the windows, if it has them.
    std::optional<std::vector<double>> bounds;
};

/// The verdict of verify_krylov_pass and every direction's windows and bounds.
struct VerifyKrylovPass {
    /// Whether the direction was verified.
    bool verified = false;
    /// The results of the directions.
    std::vector<VerifyKrylovDirectionResult> dirs;
};


// The system --------------------------------------------------------------------------------------

/// The reachability of x' = A x + B u, computed by CORALean.
class LinearSys {
  public:
    /// The dynamics matrix (n, n) in the current dtype.
    explicit LinearSys(const cora::Tensor &A);

    /// x' = A x + B u with y = C x; B (n, m) and C (p, n) are optional (no input; C = I).
    LinearSys(const cora::Tensor &A, const std::optional<cora::Tensor> &B,
              const std::optional<cora::Tensor> &C = std::nullopt);


    // Reach ---------------------------------------------------------------------------------------

    /// The reachable sets from X0 over [0, t_final] by the algorithm "standard" in steps of
    /// alg.time_step (t_final / time_step must be an integer); the Taylor series has
    /// alg.taylor_terms terms, zonotopes are reduced to alg.zonotope_order.
    ReachSet reach(const Zonotope &X0, double t_final, const dynamics::alg::Standard &alg) const;

    /// As above for x' = A x + B u with u in U (a zonotope of the input space), by
    /// `linearSys.reach` (the system needs B): every trajectory under every signal in U.
    ReachSet reach(const Zonotope &X0, const Zonotope &U, double t_final,
                   const dynamics::alg::Standard &alg) const;

    /// The input set B (U - c) and the constant input B (c + u_vec) (u_vec (m, 1)), as
    /// canonical_form.
    CanonicalForm canonical_form(const Zonotope &U, const cora::Tensor &u_vec) const;

    /// Whether B = I and C = I.
    bool is_canonical_form() const;

    /// The output set C R of a set of the state space (`linearSys.outputSet` with no input).
    Zonotope output_set(const cora::sets::Zonotope &R) const;


    // Solutions and steps -------------------------------------------------------------------------

    /// [e^{A dt}] X.
    Zonotope homogeneous_solution(const Zonotope &X, double time_step, int taylor_terms) const;

    /// The sum of the terms [A^i dt^(i+1)/(i+1)!] V and the remainder; the oracle gives the same
    /// for the time-varying, the constant and the affine solution.
    Zonotope particular_solution_time_varying(const Zonotope &V, double time_step,
                                              int taylor_terms) const;

    /// The particular solution of the constant input over a time step, for the set V.
    Zonotope particular_solution_constant(const Zonotope &V, double time_step,
                                          int taylor_terms) const;

    /// The affine solution of the system over a time step for the set V.
    Zonotope affine_solution(const Zonotope &V, double time_step, int taylor_terms) const;

    /// One step from X with the input set U and the constant input u (n).
    Step one_step(const Zonotope &X, const Zonotope &U, const cora::Tensor &u, double time_step,
                  int taylor_terms) const;

    /// One step from X as `one_step`, in CORA's closed form (`linearSys.oneStepClosedForm`); none
    /// if no Taylor order within 4096 of taylor_terms encloses e^{|A| dt}.
    std::optional<Step> one_step_closed_form(const Zonotope &X, const Zonotope &U,
                                             const cora::Tensor &u, double time_step,
                                             int taylor_terms) const;

    /// CORA's F and G with the entrywise remainder (`linearSys.taylorMatrices`); none if no Taylor
    /// order within 4096 of taylor_terms encloses e^{|A| dt}.
    std::optional<TaylorMatrices> taylor_matrices(double time_step, int taylor_terms) const;

    /// CORA's taylorMatrices at the order asked for, the remainder W from e^{|A| dt} by scaling
    /// and squaring (WCora, FCora, GCora; none without halvings).
    std::optional<TaylorMatrices> taylor_matrices_cora(double time_step, int taylor_terms) const;
    /// CORALean's MatExp.verifyCorrectionStateFloat and verifyCorrectionInputFloat at the scales
    /// of MatExp.balanceScalesFloat.
    VerifyCorrection verify_correction(double time_step) const;

    /// CORALean's MatExp.expBallFloat of A at dt (`linearSys.expBall`).
    std::optional<VerifyExpBall> exp_ball(double time_step) const;

    /// CORALean's energy weight of A and its growth factor (`linearSys.energyGrowth`).
    VerifyEnergyGrowth energy_growth(double t_final) const;

    /// CORALean's LinearSys.verifySupportFuncFloat, u in U (none without B), from <x0, G0>: (Cs C
    /// x)_q <= d_q over [0, t_final], at most `fuel` passes, by the growth of the first accepted
    /// candidate (none given: the rate 1 / t_final), else of the log norm; first `grid`'s steps.
    VerifySupportRun
    verify_support_func(const cora::Tensor &x0, const cora::Tensor &G0, const cora::Tensor &Cs,
                        const cora::Tensor &d, double t_final, double min_step, int fuel,
                        const std::optional<Zonotope> &U = std::nullopt,
                        const std::vector<VerifyGrowthCandidate> &growth = {},
                        const std::optional<VerifyStepGrid> &grid = std::nullopt,
                        bool trace = false,
                        const std::vector<std::optional<std::array<double, 2>>> &window = {},
                        bool values = false) const;

    /// CORALean's LinearSys.verifyZonotopePassFloat of x' = A x + B u, y = C x from <x0, G0>, u in
    /// <uc, GU> (none without B) on the grid, errors also in an accepted weight: per step none
    /// (propagated only) or its output set and flags; none if a step's enclosures are not computed.
    std::optional<std::vector<std::optional<VerifyZonotopeStep>>>
    verify_zonotope_pass(const cora::Tensor &x0, const cora::Tensor &G0, const cora::Tensor &uc,
                         const cora::Tensor &GU, const std::vector<VerifyZonotopeSpec> &specs,
                         const std::vector<VerifyZonotopeGridStep> &grid,
                         const std::optional<VerifyWeight> &weight = std::nullopt,
                         bool speed = false, bool values = false) const;

    /// CORALean's LinearSys.reachAdaptiveSoundFloat of x' = A x + B u, y = C x from <x0, G0>, u in
    /// <uc, GU> (none without B), errors also in an accepted weight: the steps in order; none if a
    /// step of the finest level fails or the trials run out.
    std::optional<std::vector<AdaptiveSoundStep>>
    reach_adaptive_sound(const cora::Tensor &x0, const cora::Tensor &G0, const cora::Tensor &uc,
                         const cora::Tensor &GU, const AdaptiveSoundRequest &request,
                         const std::optional<VerifyWeight> &weight = std::nullopt) const;

    /// CORALean's LinearSys.reachStandardSoundFloat of the same system, set, input and weight: the
    /// steps in order; none if the step size is not positive or a step has no enclosure.
    std::optional<std::vector<StandardSoundStep>>
    reach_standard_sound(const cora::Tensor &x0, const cora::Tensor &G0, const cora::Tensor &uc,
                         const cora::Tensor &GU, const StandardSoundRequest &request,
                         const std::optional<VerifyWeight> &weight = std::nullopt) const;

    /// CORALean's LinearSys.verifyZonotopeRunFloat on the passes' grids and the witnesses: true
    /// (verified), false (a witness holds) or none (undecided).
    std::optional<bool>
    verify_zonotope_run(const cora::Tensor &x0, const cora::Tensor &G0, const cora::Tensor &uc,
                        const cora::Tensor &GU, const std::vector<VerifyZonotopeSpec> &specs,
                        const std::vector<std::vector<VerifyZonotopeGridStep>> &passes,
                        const std::vector<VerifyZonotopeWitness> &witnesses, double t_final,
                        const std::optional<VerifyWeight> &weight = std::nullopt,
                        bool speed = false,
                        std::vector<std::optional<VerifyWitnessBoxes>> *boxes = nullptr) const;

    /// CORALean's LinearSys.verifyKrylovPassFloat of x' = A x + u, u in <uc, GU> (state space) from
    /// <x0, G0>: the directions' windows on steps of dt0, their bounds on `steps` steps of dt0 /
    /// 2^h.
    VerifyKrylovPass verify_krylov_pass(const cora::Tensor &x0, const cora::Tensor &G0,
                                        const cora::Tensor &uc, const cora::Tensor &GU,
                                        const std::vector<VerifyKrylovDirection> &dirs,
                                        int64_t groups, double dt0, int64_t halvings, int64_t steps,
                                        double eps, const std::optional<VerifyWeight> &cert) const;

    /// CORALean's LinearSys.reachKrylovSoundFloat of x' = A x + B u, y = C x from <x0, G0>, u in
    /// <uc, GU> (none without B): per vector (center, generators, columns of B) the plan of its
    /// windows, the weight of A if any; per step the output set at its end and over it.
    std::vector<Step>
    reach_krylov_sound(const cora::Tensor &x0, const cora::Tensor &G0, const cora::Tensor &uc,
                       const cora::Tensor &GU,
                       const std::vector<std::vector<std::pair<int64_t, int64_t>>> &plans,
                       const std::optional<VerifyWeight> &cert, double eps, double time_step,
                       int64_t steps, int64_t order) const;

    /// [e^{A dt}] X at the end of the step, and the enclosure of the step.
    Step post(const Zonotope &X, double time_step, int taylor_terms) const;

    /// The window of step k from the first one, R_tau (none if no admissible order exists).
    std::optional<Zonotope> init_reach(const Zonotope &R_tau, double time_step, int taylor_terms,
                                       int step) const;

    /// The error set of the input solution, with Vstat if given.
    Zonotope error_solution_adaptive(const Zonotope &Vdyn, const std::optional<Zonotope> &Vstat,
                                     double time_step, int taylor_terms) const;

  private:
    /// The request `op` with the system (A and the matrices given) and the operands `more`.
    Reply ask_system(const char *op, std::initializer_list<Operand> more) const;

    Tensor A_;
    std::optional<Tensor> B_, C_;
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
