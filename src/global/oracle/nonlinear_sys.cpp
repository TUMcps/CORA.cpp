// nonlinear_sys - lean::NonlinearSys, lin-adaptive reachability of x' = f(x, u) by CORALean
//
// See also: lean/linear_sys.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       10-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/nonlinear_sys.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/nonlinear_sys/algorithms/error_bound.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization_adaptive.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization_adaptive.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "global/exact_time.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cora::dynamics;
using namespace cora::tensor;

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// the precision of the elementary functions: unused at nearest, where the oracle answers these ops
constexpr int kPrecision = 53;

// a list of booleans, as the oracle reads the masks
Wire aux_flags(const std::vector<bool> &flags) {
    Json j = Json::array();
    for (const bool b : flags) {
        j.push(Json(b));
    }
    return Wire(j, "");
}

// the three gains of the algorithm, a column of exact scalars
Wire aux_gains(const alg::LinearizationAdaptive &alg) {
    Json data = Json::array(), column = Json::object();
    for (const double g : alg.zeta_phi) {
        data.push(Tensor::encode(g));
    }
    column.set("rows", Json(int64_t(3))).set("cols", Json(int64_t(1))).set("data", data);
    return Wire(column, "");
}

// the options of poly-adaptive the oracle reads; the others are CORA's defaults
std::vector<Operand> aux_poly_options(const alg::PolynomializationAdaptive &alg, bool empty) {
    Json data = Json::array(), column = Json::object();
    for (const double g : alg.zeta_phi) {
        data.push(Tensor::encode(g));
    }
    column.set("rows", Json(int64_t(3))).set("cols", Json(int64_t(1))).set("data", data);
    return {{"taylorTerms", alg.taylor_terms},
            {"redFactor", alg.zeta_z},
            {"decrFactor", alg.decr_factor},
            {"zetaphi", Wire(column, "")},
            {"dHused", alg.d_h_used},
            {"maxDepGenOrder", alg.max_dep_gen_order},
            {"maxPolyZonoRatio", alg.max_poly_zono_ratio},
            {"thirdOrderEmpty", empty},
            {"fuel", alg.fuel}};
}

// a reply's polynomial zonotope's interval enclosure: both blocks' row sums plus the error interval
cora::sets::Interval aux_poly_box(const Reply &set) {
    const cora::Tensor c = set.get<Tensor>("c").gather(), G = set.get<Tensor>("G").gather();
    const cora::Tensor GI = set.get<Tensor>("GI").gather();
    const auto [inf, sup] = set.get<lean::Interval>("E").gather();
    const cora::Tensor radius = G.abs().sum(-1, true) + GI.abs().sum(-1, true);
    return cora::sets::Interval(((c - radius) + inf).squeeze(-1), ((c + radius) + sup).squeeze(-1));
}

// the linear step of the oracle's linearStep option; CORA's own is left to the oracle's default
void aux_linear_step(std::vector<Operand> &request, alg::LinearStep step) {
    if (step == alg::LinearStep::closed_form) {
        request.push_back({"linearStep", "closedForm"});
    }
    if (step == alg::LinearStep::coralean) {
        request.push_back({"linearStep", "reachFloatInput"});
    }
}

// CORA's loop instead of the region (errorBound: loop, with its enlargement 1.1)
void aux_error_bound(std::vector<Operand> &request, const alg::Linearization &alg) {
    if (alg.error_bound != alg::ErrorBound::loop) {
        return;
    }
    request.push_back({"errorBound", "loop"});
    request.push_back({"enlarge", 1.1});
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Construction ------------------------------------------------------------------------------------

NonlinearSys::NonlinearSys(const cora::dynamics::NonlinearSys &sys)
    : n_(sys.dim()), m_(sys.input_dim()) {
    f_ = Json::array();
    for (const Expr &e : sys.expressions()) {
        f_.push(Json::parse(e.to_json(int(n_), [](double x) { return Tensor::encode(x); })));
    }
}

std::vector<Operand> NonlinearSys::system() const {
    return {{"n", n_}, {"m", m_}, {"f", Wire(f_, "")}, {"p", kPrecision}};
}


// The run -----------------------------------------------------------------------------------------

AdaptiveRun NonlinearSys::reach_adaptive(const Zonotope &R0, const std::optional<Zonotope> &U,
                                         double t_final, const alg::LinearizationAdaptive &alg,
                                         int max_steps) const {
    // the start set, the input set and the options of the algorithm
    std::vector<Operand> request = system();
    request.push_back({"R0", R0});
    if (U) {
        request.push_back({"U", *U});
    }
    for (const Operand &o : std::vector<Operand>{{"sets", true},
                                                 {"tFinal", t_final},
                                                 {"taylorTerms", alg.taylor_terms},
                                                 {"zonotopeOrder", alg.zonotope_order},
                                                 {"redFactor", alg.zeta_z},
                                                 {"decrFactor", alg.decr_factor},
                                                 {"zetaphi", aux_gains(alg)},
                                                 {"zetaK", alg.zeta_k},
                                                 {"fuel", alg.fuel}}) {
        request.push_back(o);
    }
    if (max_steps > 0) {
        request.push_back({"maxSteps", max_steps});
    }
    aux_linear_step(request, alg.linear_step);
    // the steps with their tensor orders, the end and the sets
    const Reply r = ask("nonlinearSys.reachAdaptive", request);
    // the time is exact in the oracle, generally not a double: the exact sum of the steps, rounded
    const std::vector<double> steps = r.get<std::vector<double>>("steps");
    ExactTime t;
    for (const double h : steps) {
        t = t + h;
    }
    return {steps, r.get<std::vector<int64_t>>("tensorOrders"), t.nearest(),
            r.get<Zonotope>("timePoint"), r.get<std::vector<Zonotope>>("timeInterval")};
}


// One adaptive step -------------------------------------------------------------------------------

AdaptiveStepResult NonlinearSys::lin_reach_adaptive(const std::optional<Zonotope> &U,
                                                    const Zonotope &R, const AdaptiveStepState &st,
                                                    double t_final,
                                                    const alg::LinearizationAdaptive &alg) const {
    // the orders as naturals, null for Inf
    Json orders = Json::array();
    for (const int64_t q : st.orders) {
        orders.push(q < 0 ? Json() : Json(q));
    }
    // the set, the input set, the options and the state of the step
    std::vector<Operand> request = system();
    request.push_back({"R", R});
    if (U) {
        request.push_back({"U", *U});
    }
    for (const Operand &o :
         std::vector<Operand>{{"tFinal", t_final},
                              {"taylorTerms", alg.taylor_terms},
                              {"zonotopeOrder", alg.zonotope_order},
                              {"redFactor", alg.zeta_z},
                              {"decrFactor", alg.decr_factor},
                              {"zetaphi", aux_gains(alg)},
                              {"zetaK", alg.zeta_k},
                              {"fuel", alg.fuel},
                              // the state
                              {"i", st.i},
                              {"t", st.t},
                              {"timeStep", st.time_step},
                              {"finitehorizon", st.finitehorizon},
                              {"varphi", st.varphi},
                              {"errAdmHorizon", Tensor::from(st.err_adm_horizon)},
                              {"errAdmDeltatopt", Tensor::from(st.err_adm_deltatopt)},
                              {"tensorOrder", st.tensor_order},
                              {"orders", Wire(orders, "")},
                              {"minorder", st.minorder},
                              {"zeroWidthDim", st.zero_width},
                              {"kappaDeltat", st.kappa_deltat},
                              {"kappaAbstrerr", st.kappa_abstrerr}}) {
        request.push_back(o);
    }
    // the step sizes so far, latest first
    Json steps = Json::array();
    for (const double h : st.steps) {
        steps.push(Tensor::encode(h));
    }
    request.push_back({"steps", Wire(steps, "")});
    aux_linear_step(request, alg.linear_step);
    const Reply r = ask("nonlinearSys.linReachAdaptive", request);
    return {r.get<double>("timeStep"),    r.get<double>("finitehorizon"),
            r.get<double>("varphi"),      r.get<int64_t>("tensorOrder"),
            r.get<Zonotope>("timePoint"), r.get<Zonotope>("timeInterval")};
}


// The step ----------------------------------------------------------------------------------------

std::optional<PolyLinReachResult>
NonlinearSys::lin_reach_poly(const std::optional<Zonotope> &U, const PolyZonotope &R,
                             const alg::Linearization &alg,
                             const std::optional<cora::Tensor> &abstrerr, bool reduce) const {
    // the set, the input set and the options of the step
    std::vector<Operand> request = system();
    request.push_back({"R", R});
    if (U) {
        request.push_back({"U", *U});
    }
    for (const Operand &o : std::vector<Operand>{{"timeStep", alg.time_step},
                                                 {"taylorTerms", alg.taylor_terms},
                                                 {"zonotopeOrder", alg.zonotope_order},
                                                 {"enlarge", 1.1},
                                                 {"reduce", reduce}}) {
        request.push_back(o);
    }
    if (abstrerr) {
        request.push_back({"abstrerr", Tensor::from(*abstrerr)});
    }
    // a failed step is an error of the oracle: no step
    try {
        const Reply r = ask("nonlinearSys.linReachPoly", request);
        return PolyLinReachResult{r.get<PolyZonotope>("timeInterval"),
                                  r.get<PolyZonotope>("timePoint"),
                                  r.get<Tensor>("abstrerr").gather()};
    } catch (const std::runtime_error &) {
        return std::nullopt;
    }
}

std::optional<LinReachResult> NonlinearSys::lin_reach(const std::optional<Zonotope> &U,
                                                      const Zonotope &R,
                                                      const alg::Linearization &alg,
                                                      const std::optional<cora::Tensor> &abstrerr,
                                                      bool with_abstrerr) const {
    // the window, the input set and the options of the step
    std::vector<Operand> request = system();
    request.push_back({"R", R});
    if (U) {
        request.push_back({"U", *U});
    }
    for (const Operand &o : std::vector<Operand>{{"timeStep", alg.time_step},
                                                 {"taylorTerms", alg.taylor_terms},
                                                 {"zonotopeOrder", alg.zonotope_order}}) {
        request.push_back(o);
    }
    aux_linear_step(request, alg.linear_step);
    aux_error_bound(request, alg);
    if (abstrerr) {
        request.push_back({"abstrerr", Tensor::from(*abstrerr)});
    }
    // a failed step is an error of the oracle: no step
    try {
        const Reply r = ask("nonlinearSys.linReach", request);
        LinReachResult out{r.get<Zonotope>("timeInterval"), r.get<Zonotope>("timePoint"),
                           std::nullopt};
        if (with_abstrerr) {
            out.abstrerr = r.get<Tensor>("abstrerr").gather();
        }
        return out;
    } catch (const std::runtime_error &) {
        return std::nullopt;
    }
}

std::optional<std::vector<Zonotope>> NonlinearSys::reach(const Zonotope &X0,
                                                         const std::optional<Zonotope> &U,
                                                         double t_final,
                                                         const alg::Linearization &alg) const {
    // the window, the input set and the options of the run
    std::vector<Operand> request = system();
    request.push_back({"X0", X0});
    if (U) {
        request.push_back({"U", *U});
    }
    for (const Operand &o : std::vector<Operand>{{"tFinal", t_final},
                                                 {"timeStep", alg.time_step},
                                                 {"taylorTerms", alg.taylor_terms},
                                                 {"zonotopeOrder", alg.zonotope_order}}) {
        request.push_back(o);
    }
    aux_linear_step(request, alg.linear_step);
    aux_error_bound(request, alg);
    // a failed step is an error of the oracle: no run
    try {
        return ask("nonlinearSys.reach", request).get<std::vector<Zonotope>>("timeInterval");
    } catch (const std::runtime_error &) {
        return std::nullopt;
    }
}

PolyAdaptiveRun NonlinearSys::reach_poly_adaptive(const Zonotope &R0,
                                                  const std::optional<Zonotope> &U, double t_final,
                                                  int max_steps,
                                                  const alg::PolynomializationAdaptive &alg,
                                                  bool third_order_empty) const {
    // the start set, the input set and the options of the algorithm
    std::vector<Operand> request = system();
    request.push_back({"R0", R0});
    if (U) {
        request.push_back({"U", *U});
    }
    request.push_back({"sets", true});
    request.push_back({"tFinal", t_final});
    request.push_back({"maxSteps", max_steps});
    // the steps and the sets over them
    for (const Operand &o : aux_poly_options(alg, third_order_empty)) {
        request.push_back(o);
    }
    const Reply r = ask("nonlinearSys.reachPolyAdaptive", request);
    PolyAdaptiveRun run{r.get<std::vector<double>>("steps"),
                        r.get<double>("t"),
                        aux_poly_box(r.member("timePoint")),
                        {}};
    for (const Reply &set : r.list("timeInterval")) {
        run.time_interval.push_back(aux_poly_box(set));
    }
    return run;
}

std::optional<PolyAdaptivePassResult>
NonlinearSys::lin_reach_poly_adaptive_pass(const std::optional<Zonotope> &U, const Zonotope &R,
                                           double time_step, const cora::Tensor &error_adm,
                                           const alg::PolynomializationAdaptive &alg,
                                           bool third_order_empty) const {
    // the request: the system, the sets and the step
    std::vector<Operand> request = system();
    request.push_back({"R", R});
    if (U) {
        request.push_back({"U", *U});
    }
    request.push_back({"timeStep", time_step});
    request.push_back({"errorAdm", Tensor::from(error_adm)});
    request.push_back({"zonotopeOrder", 1000});
    // a pass takes only these options
    (void)third_order_empty;
    for (const Operand &o : std::vector<Operand>{
             {"taylorTerms", alg.taylor_terms}, {"redFactor", alg.zeta_z}, {"fuel", alg.fuel}}) {
        request.push_back(o);
    }
    try {
        const Reply r = ask("nonlinearSys.linReachPolyAdaptivePass", request);
        return PolyAdaptivePassResult{aux_poly_box(r.member("timeInterval")),
                                      aux_poly_box(r.member("timePoint")),
                                      r.get<Tensor>("A").gather(),
                                      r.get<Tensor>("xs").gather(),
                                      r.get<Tensor>("trueError").gather(),
                                      r.get<Tensor>("abstrerr").gather(),
                                      r.get<std::vector<bool>>("Gzero")};
    } catch (const std::runtime_error &) {
        return std::nullopt;
    }
}

std::optional<AdaptivePassResult> NonlinearSys::lin_reach_adaptive_pass(
    const std::optional<Zonotope> &U, const Zonotope &R, double time_step, int tensor_order,
    const cora::Tensor &error_adm, const alg::LinearizationAdaptive &alg) const {
    // the window, the input set and the state of the pass
    std::vector<Operand> request = system();
    request.push_back({"R", R});
    if (U) {
        request.push_back({"U", *U});
    }
    for (const Operand &o : std::vector<Operand>{{"timeStep", time_step},
                                                 {"taylorTerms", alg.taylor_terms},
                                                 {"zonotopeOrder", alg.zonotope_order},
                                                 {"tensorOrder", tensor_order},
                                                 {"errorAdm", Tensor::from(error_adm)},
                                                 {"redFactor", alg.zeta_z},
                                                 {"fuel", alg.fuel}}) {
        request.push_back(o);
    }
    aux_linear_step(request, alg.linear_step);
    // the loop's failure is an error of the oracle: no pass
    try {
        const Reply r = ask("nonlinearSys.linReachAdaptivePass", request);
        return AdaptivePassResult{r.get<Zonotope>("timeInterval"),
                                  r.get<Zonotope>("timePoint"),
                                  r.get<Zonotope>("Rmax"),
                                  r.get<Tensor>("A").gather(),
                                  r.get<Tensor>("xs").gather(),
                                  r.get<Tensor>("trueError").gather(),
                                  r.get<Tensor>("abstrerr").gather(),
                                  r.get<std::vector<bool>>("Gzero")};
    } catch (const std::runtime_error &) {
        return std::nullopt;
    }
}

AbstrErrResult NonlinearSys::abstr_err_adaptive(const std::optional<Zonotope> &U,
                                                const cora::Tensor &xs, const Zonotope &Rmax,
                                                int tensor_order, double red_factor) const {
    // the linearization point, the set around it and the order of the error
    std::vector<Operand> request = system();
    request.push_back({"xs", Tensor::from(xs)});
    request.push_back({"Rmax", Rmax});
    if (U) {
        request.push_back({"U", *U});
    }
    request.push_back({"tensorOrder", tensor_order});
    request.push_back({"redFactor", red_factor});
    const Reply r = ask("nonlinearSys.abstrErrAdaptive", request);
    return {r.get<Zonotope>("VerrorDyn"), r.get<Tensor>("trueError").gather()};
}

std::vector<std::optional<int64_t>>
NonlinearSys::orders_adaptive(const std::optional<Zonotope> &U, const cora::Tensor &A,
                              const cora::Tensor &xs, const std::vector<bool> &zero_width,
                              const std::vector<bool> &g_zero) const {
    // the input set, the matrix of the linearization and the flags of the dimensions
    std::vector<Operand> request = system();
    if (U) {
        request.push_back({"U", *U});
    }
    request.push_back({"A", Tensor::from(A)});
    request.push_back({"xs", Tensor::from(xs)});
    request.push_back({"zeroWidthDim", aux_flags(zero_width)});
    request.push_back({"Gzero", aux_flags(g_zero)});
    return ask("nonlinearSys.ordersAdaptive", request)
        .get<std::vector<std::optional<int64_t>>>("orders");
}


// The linear step of poly-adaptive ----------------------------------------------------------------

// the system is x' = A x + u alone: the op reads no dynamics of f
PolyWindowResult NonlinearSys::poly_window(const cora::Tensor &A, double time_step,
                                           int taylor_terms, double red_factor, const Zonotope &V,
                                           const PolyZonotope &X0,
                                           const std::optional<PolyZonotope> &Vs) {
    std::vector<Operand> request{{"n", A.size(-1)},
                                 {"A", Tensor::from(A)},
                                 {"timeStep", time_step},
                                 {"taylorTerms", taylor_terms},
                                 {"redFactor", red_factor},
                                 {"p", kPrecision},
                                 {"V", V},
                                 {"X0", X0}};
    if (Vs) {
        request.push_back({"Vs", *Vs});
    }
    const Reply r = ask("nonlinearSys.polyWindow", request);
    return {r.get<PolyZonotope>("timeInterval"), r.get<PolyZonotope>("diff"),
            Vs ? std::optional<PolyZonotope>(r.get<PolyZonotope>("timePoint")) : std::nullopt};
}


// The tuning formulas -----------------------------------------------------------------------------

// the formulas read the constants of the algorithm and nothing of the dynamics
double NonlinearSys::optimal_delta_t_adaptive(const alg::LinearizationAdaptive &alg,
                                              double red_factor, double r_radius, double rerr1,
                                              double deltat, double varphimin, double zeta_p) {
    return ask("nonlinearSys.optimalDeltatAdaptive", {{"p", kPrecision},
                                                      {"decrFactor", alg.decr_factor},
                                                      {"redFactor", red_factor},
                                                      {"rR", r_radius},
                                                      {"rerr1", rerr1},
                                                      {"deltat", deltat},
                                                      {"varphimin", varphimin},
                                                      {"zetaP", zeta_p}})
        .get<double>("value");
}

// the gain over a change of the step size from prev to curr
double NonlinearSys::varphi_total_adaptive(const alg::LinearizationAdaptive &alg, double varphi,
                                           double varphi_lim, double prev, double curr) {
    return ask("nonlinearSys.varphiTotalAdaptive", {{"p", kPrecision},
                                                    {"varphi", varphi},
                                                    {"varphiLim", varphi_lim},
                                                    {"prev", prev},
                                                    {"curr", curr},
                                                    {"decrFactor", alg.decr_factor}})
        .get<double>("value");
}

// the gain that explains the errors of two step sizes
double NonlinearSys::varphi_est_adaptive(const alg::LinearizationAdaptive &alg,
                                         const cora::Tensor &abstrerr_h,
                                         const cora::Tensor &abstrerr, double horizon,
                                         double deltat, const std::vector<bool> &mask,
                                         int minorder) {
    return ask("nonlinearSys.varphiEstAdaptive", {{"n", abstrerr.numel()},
                                                  {"p", kPrecision},
                                                  {"horizon", horizon},
                                                  {"deltat", deltat},
                                                  {"abstrerrH", Tensor::from(abstrerr_h)},
                                                  {"abstrerr", Tensor::from(abstrerr)},
                                                  {"decrFactor", alg.decr_factor},
                                                  {"mask", aux_flags(mask)},
                                                  {"minorder", minorder},
                                                  {"fuel", alg.fuel}})
        .get<double>("value");
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
