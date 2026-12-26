// linear_sys - lean::LinearSys, the reachability of x' = A x + B u computed by CORALean
//
// See also: lean/zonotope.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   16-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/linear_sys.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/options.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"

#include "cora/global/oracle/request.h"
#include "cora/global/tensor/tolerance.h"
#include "global/horizon_step.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace cora::dynamics;

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The fields of a zonotope verification: x0, G0, the input (with B), C (the identity without one)
/// and the specifications {safe, A, b}.
std::vector<Operand> aux_zonotope_fields(const Tensor &A, const std::optional<Tensor> &B,
                                         const std::optional<Tensor> &C, const cora::Tensor &x0,
                                         const cora::Tensor &G0, const cora::Tensor &uc,
                                         const cora::Tensor &GU,
                                         const std::vector<VerifyZonotopeSpec> &specs) {
    const int64_t n = A.rows();
    std::vector<double> eye(std::size_t(n) * n, 0.0);
    for (int64_t i = 0; i < n; ++i) {
        eye[std::size_t(i) * n + i] = 1.0;
    }
    // the system, the initial set and the input
    std::vector<Operand> fields{{"A", A}, {"x0", Tensor(x0)}, {"G0", Tensor(G0)}};
    if (B) {
        fields.push_back({"B", *B});
        fields.push_back({"uc", Tensor(uc)});
        fields.push_back({"GU", Tensor(GU)});
    }
    fields.push_back({"C", C ? *C : Tensor(cora::Tensor::like(x0, eye, {n, n}))});
    // the specifications, each {safe, A, b}
    Json js = Json::array();
    for (const VerifyZonotopeSpec &S : specs) {
        js.push(Json::object()
                    .set("safe", Json(S.safe))
                    .set("A", Tensor(S.A).to_json())
                    .set("b", Tensor(S.b).to_json()));
    }
    fields.push_back({"specs", Wire(js, "")});
    return fields;
}

/// A grid as the wire's array of {timeStep, full, budget}.
Json aux_grid_json(const std::vector<VerifyZonotopeGridStep> &grid) {
    Json jg = Json::array();
    for (const VerifyZonotopeGridStep &g : grid) {
        jg.push(Json::object()
                    .set("timeStep", Wire(g.time_step).json)
                    .set("full", Json(g.full))
                    .set("budget", Wire(g.budget).json));
    }
    return jg;
}

/// The optional weight as the fields P, L, a and growth (none: no fields).
void aux_weight_fields(std::vector<Operand> &fields, const std::optional<VerifyWeight> &weight) {
    if (!weight) {
        return;
    }
    fields.push_back({"P", Tensor(weight->P)});
    fields.push_back({"L", Tensor(weight->L)});
    fields.push_back({"a", weight->a});
    fields.push_back({"growth", weight->growth});
}

/// The field of the curvature from the speed (matrix: no field, the default).
void aux_curvature_field(std::vector<Operand> &fields, bool speed) {
    if (speed) {
        fields.push_back({"curvature", Wire(Json("speed"), "")});
    }
}


/// An output set {c, G, r}.
SoundOutputSet aux_output_set(const Reply &set) {
    return {set.get<Tensor>("c"), set.get<Tensor>("r"), set.get<std::vector<Tensor>>("G")};
}

/// A step of the adaptive reach, its sets null where it is skipped.
AdaptiveSoundStep aux_adaptive_step(const Reply &s) {
    AdaptiveSoundStep step{s.get<int64_t>("start"),
                           s.get<int64_t>("width"),
                           s.get<double>("timeStep"),
                           s.get<double>("budget"),
                           s.get<double>("error"),
                           s.get<double>("errorEnd"),
                           std::nullopt};
    const Reply over = s.member("timeInterval");
    if (!over.is_null()) {
        step.sets.emplace(aux_output_set(over), aux_output_set(s.member("timePoint")));
    }
    return step;
}

/// The oracle's reply, or none where its failure says `refusal`: the reach has no steps; any other
/// failure (a request it cannot read) is raised.
std::optional<Reply> aux_ask_steps(const char *op, const std::vector<Operand> &fields,
                                   const std::string &refusal) {
    try {
        return ask(op, fields);
    } catch (const std::runtime_error &error) {
        const std::string text = error.what();
        if (text.find(refusal) == std::string::npos) {
            CORA_FAIL(Error::special_error, text);
        }
        return std::nullopt;
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::LinearSys are wrong.
void aux_check_inputs(const Tensor &A_) {
    if (!(A_.rows() == A_.cols())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("the dynamics matrix must be square"));
    }
}

/// Raises if the inputs of LinearSys::reach are wrong.
void aux_check_inputs(const Zonotope &X0, const Tensor &A, double t_final, double time_step) {
    if (!(X0.center().dtype() == A.dtype())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("lean reach: the system and the initial set must share one dtype"));
    }
    const double steps = t_final / time_step;
    if (!(t_final > 0 && std::abs(steps - std::round(steps)) <= numerics::kStepCount * steps)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("lean reach: t_final must be a positive multiple of time_step"));
    }
}

/// Raises if the inputs of LinearSys::reach are wrong.
void aux_check_inputs(const std::optional<Tensor> &B, double t_final, const alg::Standard &alg) {
    if (!(B.has_value())) {
        CORA_FAIL(Error::wrong_value, std::string("lean reach: an input set needs the matrix B"));
    }
    const double steps = t_final / alg.time_step;
    if (!(t_final > 0 && std::abs(steps - std::round(steps)) <= numerics::kStepCount * steps)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("lean reach: t_final must be a positive multiple of time_step"));
    }
}

/// A pass of the reply's `trace`.
VerifySupportPass aux_support_pass(const Reply &p) {
    VerifySupportPass out;
    out.time_step = p.get<double>("timeStep");
    out.num_steps = p.get<int64_t>("nrSteps");
    out.outcome = p.get<std::string>("outcome");
    out.ran = p.has("flag");
    if (!out.ran) {
        return out;
    }
    // the constants of the run
    out.r_d = p.get<double>("rD");
    out.Y = p.get<double>("Y");
    out.f = p.get<double>("f");
    out.beta_f = p.get<double>("betaF");
    out.beta_w = p.get<double>("betaW");
    out.beta_g = p.get<double>("betaG");
    out.beta_u = p.get<double>("betaU");
    // a matrix per quantity, a row per step, and the flags
    out.E = p.get<Tensor>("E").gather();
    out.up = p.get<Tensor>("up").gather();
    out.curv = p.get<Tensor>("curv").gather();
    out.input_g = p.get<Tensor>("inputG").gather();
    out.cw = p.get<Tensor>("cw").gather();
    out.cwd = p.get<Tensor>("cwd").gather();
    out.cov = p.get<Tensor>("cov").gather();
    out.cin = p.get<Tensor>("cin").gather();
    out.low = p.get<Tensor>("low").gather();
    for (const Json &row : p.get<Json>("flag").items) {
        std::vector<bool> flags;
        flags.reserve(row.items.size());
        for (const Json &b : row.items) {
            flags.push_back(b.boolean);
        }
        out.flag.push_back(std::move(flags));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Construction ------------------------------------------------------------------------------------

LinearSys::LinearSys(const cora::Tensor &A) : A_(Tensor::from(A)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A_);
    }
}

LinearSys::LinearSys(const cora::Tensor &A, const std::optional<cora::Tensor> &B,
                     const std::optional<cora::Tensor> &C)
    : LinearSys(A) {
    if (B) {
        B_ = Tensor::from(*B);
    }
    if (C) {
        C_ = Tensor::from(*C);
    }
}

// the system's matrices go with every request
Reply LinearSys::ask_system(const char *op, std::initializer_list<Operand> more) const {
    std::vector<Operand> operands{{"A", A_}};
    if (B_) {
        operands.push_back({"B", *B_});
    }
    if (C_) {
        operands.push_back({"C", *C_});
    }
    for (const Operand &o : more) {
        operands.push_back(o);
    }
    return ask(op, operands);
}

ReachSet LinearSys::reach(const Zonotope &X0, double t_final, const alg::Standard &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_options(alg);
    }

    const double time_step = horizon_step(alg.time_step, t_final);
    const int taylor_terms = alg.taylor_terms, zonotope_order = alg.zonotope_order;

    if (checks.on()) {
        aux_check_inputs(X0, A_, t_final, time_step);
    }

    // the times are exact doubles, not values of the dtype
    const Reply r = ask("linearSysReach", {{"A", A_},
                                           {"X0", X0},
                                           {"timeStep", time_step},
                                           {"tFinal", t_final},
                                           {"taylorTerms", taylor_terms},
                                           {"zonotopeOrder", zonotope_order}});
    return {r.get<std::vector<Zonotope>>("timePoint"),
            r.get<std::vector<Zonotope>>("timeInterval")};
}

ReachSet LinearSys::reach(const Zonotope &X0, const Zonotope &U, double t_final,
                          const alg::Standard &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_options(alg);
    }

    if (checks.on()) {
        aux_check_inputs(B_, t_final, alg);
    }

    // the times are exact doubles; the start time is 0
    const Reply r =
        ask_system("linearSys.reach", {{"X0", X0},
                                       {"U", U},
                                       {"tStart", 0.0},
                                       {"tFinal", t_final},
                                       {"timeStep", horizon_step(alg.time_step, t_final)},
                                       {"taylorTerms", alg.taylor_terms},
                                       {"zonotopeOrder", alg.zonotope_order},
                                       {"linAlg", std::string("standard")}});
    return {r.get<std::vector<Zonotope>>("timePoint"),
            r.get<std::vector<Zonotope>>("timeInterval")};
}


// Operations --------------------------------------------------------------------------------------

CanonicalForm LinearSys::canonical_form(const Zonotope &U, const cora::Tensor &u_vec) const {
    // CORA.cpp's systems have no disturbance and no noise: their sets have no dimension
    const cora::Tensor none = u_vec.zeros_like({0, 1});
    const Zonotope empty(none, u_vec.zeros_like({0, 0}));
    const Reply r = ask_system("linearSys.canonicalForm", {{"U", U},
                                                           {"uVec", Tensor::from(u_vec)},
                                                           {"W", empty},
                                                           {"V", empty},
                                                           {"vVec", Tensor::from(none)}});
    return {r.get<Zonotope>("U"), r.get<Interval>("u")};
}

// one request per op of the oracle from here on
bool LinearSys::is_canonical_form() const {
    return ask_system("linearSys.isCanonicalForm", {}).get<bool>("value");
}

Zonotope LinearSys::output_set(const cora::sets::Zonotope &R) const {
    // no input and no noise: their sets have no dimension
    const cora::Tensor none = R.center().zeros_like({0, 1});
    const Zonotope empty(none, R.center().zeros_like({0, 0}));
    return ask_system("linearSys.outputSet", {{"R", Zonotope(R)}, {"U", empty}}).get<Zonotope>("Z");
}

// the solutions of a step take the set, the step size and the order
Zonotope LinearSys::homogeneous_solution(const Zonotope &X, double time_step,
                                         int taylor_terms) const {
    return ask_system("linearSys.homogeneousSolution",
                      {{"X", X}, {"timeStep", time_step}, {"taylorTerms", taylor_terms}})
        .get<Zonotope>("Z");
}

// the input solutions of a step, with the step size r as the oracle names it
Zonotope LinearSys::particular_solution_time_varying(const Zonotope &V, double time_step,
                                                     int taylor_terms) const {
    return ask_system("linearSys.particularSolution_timeVarying",
                      {{"V", V}, {"r", time_step}, {"taylorTerms", taylor_terms}})
        .get<Zonotope>("Z");
}

Zonotope LinearSys::particular_solution_constant(const Zonotope &V, double time_step,
                                                 int taylor_terms) const {
    return ask_system("linearSys.particularSolution_constant",
                      {{"V", V}, {"r", time_step}, {"taylorTerms", taylor_terms}})
        .get<Zonotope>("Z");
}

Zonotope LinearSys::affine_solution(const Zonotope &V, double time_step, int taylor_terms) const {
    return ask_system("linearSys.affineSolution",
                      {{"V", V}, {"r", time_step}, {"taylorTerms", taylor_terms}})
        .get<Zonotope>("Z");
}


// The steps ---------------------------------------------------------------------------------------

// whole steps: a step of reach, and the homogeneous step the oracle calls post
Step LinearSys::one_step(const Zonotope &X, const Zonotope &U, const cora::Tensor &u,
                         double time_step, int taylor_terms) const {
    // the oracle names the constant input u and the step size timeStep
    const Reply r =
        ask_system("linearSys.oneStep", {{"X", X},
                                         {"U", U},
                                         {"u", Tensor::from(u.ndim() == 1 ? u.expand_dims(-1) : u)},
                                         {"timeStep", time_step},
                                         {"taylorTerms", taylor_terms}});
    return {r.get<Zonotope>("timePoint"), r.get<Zonotope>("timeInterval")};
}

std::optional<Step> LinearSys::one_step_closed_form(const Zonotope &X, const Zonotope &U,
                                                    const cora::Tensor &u, double time_step,
                                                    int taylor_terms) const {
    // the same operands as one_step; the answer is null if no order encloses the exponential
    const Reply r = ask_system("linearSys.oneStepClosedForm",
                               {{"X", X},
                                {"U", U},
                                {"u", Tensor::from(u.ndim() == 1 ? u.expand_dims(-1) : u)},
                                {"timeStep", time_step},
                                {"taylorTerms", taylor_terms}});
    // both sets or none
    const auto point = r.get<std::optional<Zonotope>>("timePoint");
    if (!point) {
        return std::nullopt;
    }
    return Step{*point, r.get<Zonotope>("timeInterval")};
}

std::optional<TaylorMatrices> LinearSys::taylor_matrices(double time_step, int taylor_terms) const {
    const Reply r = ask_system("linearSys.taylorMatrices",
                               {{"timeStep", time_step}, {"taylorTerms", taylor_terms}});
    // all four fields or none
    const auto order = r.get<std::optional<int64_t>>("order");
    if (!order) {
        return std::nullopt;
    }
    return TaylorMatrices{*order, r.get<Tensor>("W"), r.get<Interval>("FEntrywise"),
                          r.get<Interval>("GEntrywise")};
}

std::optional<TaylorMatrices> LinearSys::taylor_matrices_cora(double time_step,
                                                              int taylor_terms) const {
    const Reply r = ask_system("linearSys.taylorMatrices",
                               {{"timeStep", time_step}, {"taylorTerms", taylor_terms}});
    // all three fields or none
    const auto W = r.get<std::optional<Tensor>>("WCora");
    if (!W) {
        return std::nullopt;
    }
    return TaylorMatrices{taylor_terms, *W, r.get<Interval>("FCora"), r.get<Interval>("GCora")};
}

VerifyCorrection LinearSys::verify_correction(double time_step) const {
    const Reply r = ask_system("linearSys.verifyCorrection", {{"timeStep", time_step}});
    VerifyCorrection out{r.get<Tensor>("scales"), std::nullopt, std::nullopt};
    // an order and a matrix, or null for both
    if (const auto order = r.get<std::optional<int64_t>>("FOrder")) {
        out.F = std::make_pair(*order, r.get<Interval>("F"));
    }
    if (const auto order = r.get<std::optional<int64_t>>("GOrder")) {
        out.G = std::make_pair(*order, r.get<Interval>("G"));
    }
    return out;
}

std::optional<VerifyExpBall> LinearSys::exp_ball(double time_step) const {
    // D and r, or nothing where no halving count or order is found
    const Reply r = ask("linearSys.expBall", {{"A", A_}, {"timeStep", time_step}});
    const auto D = r.get<std::optional<Tensor>>("D");
    if (!D) {
        return std::nullopt;
    }
    return VerifyExpBall{*D, r.get<double>("r")};
}

VerifyEnergyGrowth LinearSys::energy_growth(double t_final) const {
    // the weight and the factor, each null where there is none
    const Reply r = ask("linearSys.energyGrowth", {{"A", A_}, {"tFinal", t_final}});
    return VerifyEnergyGrowth{r.get<std::optional<Tensor>>("P"),
                              r.get<std::optional<double>>("kappa")};
}

VerifySupportRun LinearSys::verify_support_func(
    const cora::Tensor &x0, const cora::Tensor &G0, const cora::Tensor &Cs, const cora::Tensor &d,
    double t_final, double min_step, int fuel, const std::optional<Zonotope> &U,
    const std::vector<VerifyGrowthCandidate> &growth, const std::optional<VerifyStepGrid> &grid,
    bool trace, const std::vector<std::optional<std::array<double, 2>>> &window,
    bool values) const {
    // the output matrix, the identity without one
    const int64_t n = A_.rows();
    std::vector<double> eye(std::size_t(n) * n, 0.0);
    for (int64_t i = 0; i < n; ++i) {
        eye[std::size_t(i) * n + i] = 1.0;
    }
    const Tensor C = C_ ? *C_ : Tensor(cora::Tensor::like(x0, eye, {n, n}));
    // the verdict, the statistics, and the falsifying step and halfspace if falsified
    std::vector<Operand> fields{
        {"A", A_},        {"x0", Tensor(x0)},  {"G0", Tensor(G0)},    {"Cs", Tensor(Cs)}, {"C", C},
        {"d", Tensor(d)}, {"tFinal", t_final}, {"minStep", min_step}, {"fuel", fuel}};
    // the input: B, the center and the generators of U
    if (B_ && U) {
        fields.push_back({"B", *B_});
        fields.push_back({"uc", Tensor(U->center())});
        fields.push_back({"GU", Tensor(U->generators())});
    }
    // the candidates of the growth bound, no field without one
    if (!growth.empty()) {
        Json candidates = Json::array();
        for (const VerifyGrowthCandidate &c : growth) {
            Json entry = Json::object().set("rate", Wire(c.rate).json);
            if (c.P) {
                entry.set("P", Tensor(*c.P).to_json());
            }
            candidates.push(entry);
        }
        fields.push_back({"growth", Wire(candidates, "")});
    }
    // the steps, no fields for CORALean's defaults
    if (grid) {
        fields.push_back({"steps", grid->steps});
        fields.push_back({"shrink", grid->shrink});
    }
    if (trace) {
        fields.push_back({"trace", true});
    }
    // a closed window per halfspace, null for the whole horizon
    if (!window.empty()) {
        Json ws = Json::array();
        for (const std::optional<std::array<double, 2>> &w : window) {
            ws.push(w ? Json::object().set("lo", Wire((*w)[0]).json).set("hi", Wire((*w)[1]).json)
                      : Json());
        }
        fields.push_back({"window", Wire(ws, "")});
    }
    if (values) {
        fields.push_back({"values", true});
    }
    const Reply r = ask("linearSys.verifySupportFunc", fields);
    // the reply's fields in VerifySupportRun's order
    VerifySupportRun out{r.get<bool>("verified"),
                         r.get<bool>("falsified"),
                         r.get<int64_t>("iterations"),
                         r.get<int64_t>("nrSteps"),
                         r.get<double>("timeStep"),
                         r.get<std::optional<int64_t>>("falsStep"),
                         r.get<std::optional<int64_t>>("falsSpec"),
                         {},
                         0,
                         0,
                         std::nullopt};
    for (const Reply &p : trace ? r.list("trace") : std::vector<Reply>{}) {
        out.trace.push_back(aux_support_pass(p));
    }
    // the growth bound and, for a violation, its witness
    if (values) {
        out.kappa = r.get<double>("kappa");
        out.mu = r.get<double>("mu");
        const Reply w = r.member("witness");
        if (!w.is_null()) {
            out.witness =
                VerifySupportWitness{w.get<Tensor>("x0").gather().data(),
                                     w.get<Tensor>("u").gather().data(), w.get<bool>("proven")};
        }
    }
    return out;
}

Step LinearSys::post(const Zonotope &X, double time_step, int taylor_terms) const {
    // the time-point and the time-interval set of one step
    const Reply r = ask_system("linearSys.post",
                               {{"X", X}, {"timeStep", time_step}, {"taylorTerms", taylor_terms}});
    return {r.get<Zonotope>("timePoint"), r.get<Zonotope>("timeInterval")};
}

std::optional<Zonotope> LinearSys::init_reach(const Zonotope &R_tau, double time_step,
                                              int taylor_terms, int step) const {
    return ask_system("linearSys.initReach", {{"Rtau", R_tau},
                                              {"timeStep", time_step},
                                              {"taylorTerms", taylor_terms},
                                              {"step", step}})
        .get<std::optional<Zonotope>>("Z");
}

// the static part is left out of the request when there is none
Zonotope LinearSys::error_solution_adaptive(const Zonotope &Vdyn,
                                            const std::optional<Zonotope> &Vstat, double time_step,
                                            int taylor_terms) const {
    const Operand times{"timeStep", time_step}, order{"taylorTerms", taylor_terms};
    if (!Vstat) {
        return ask_system("linearSys.errorSolution_adaptive", {{"Vdyn", Vdyn}, times, order})
            .get<Zonotope>("Z");
    }
    return ask_system("linearSys.errorSolution_adaptive",
                      {{"Vdyn", Vdyn}, {"Vstat", *Vstat}, times, order})
        .get<Zonotope>("Z");
}


// The zonotope verification ----------------------------------------------------------------------

std::optional<std::vector<std::optional<VerifyZonotopeStep>>> LinearSys::verify_zonotope_pass(
    const cora::Tensor &x0, const cora::Tensor &G0, const cora::Tensor &uc, const cora::Tensor &GU,
    const std::vector<VerifyZonotopeSpec> &specs, const std::vector<VerifyZonotopeGridStep> &grid,
    const std::optional<VerifyWeight> &weight, bool speed, bool values) const {
    std::vector<Operand> fields = aux_zonotope_fields(A_, B_, C_, x0, G0, uc, GU, specs);
    if (values) {
        fields.push_back({"values", true});
    }
    fields.push_back({"grid", Wire(aux_grid_json(grid), "")});
    aux_weight_fields(fields, weight);
    aux_curvature_field(fields, speed);
    const Reply r = ask("linearSys.verifyZonotopePass", fields);
    // null steps: a step's enclosures are not computed (an empty grid has no steps either way)
    const std::vector<Reply> steps = r.list("steps");
    if (steps.empty() && !grid.empty()) {
        return std::nullopt;
    }
    // per step: none (propagated only), or its output set and flags
    std::vector<std::optional<VerifyZonotopeStep>> out;
    for (const Reply &s : steps) {
        if (s.is_null()) {
            out.emplace_back(std::nullopt);
            continue;
        }
        const Reply set = s.member("set");
        out.emplace_back(VerifyZonotopeStep{set.get<Tensor>("c"),
                                            set.get<Tensor>("r"),
                                            set.get<std::vector<Tensor>>("G"),
                                            s.get<std::vector<bool>>("flags"),
                                            {}});
        // the supports, per specification and row
        if (values) {
            for (const std::vector<std::string> &spec :
                 s.get<std::vector<std::vector<std::string>>>("support")) {
                out.back()->support.emplace_back();
                for (const std::string &v : spec) {
                    out.back()->support.back().push_back(Tensor::decode(v));
                }
            }
        }
    }
    return out;
}


// The adaptive reach ------------------------------------------------------------------------------

std::optional<std::vector<AdaptiveSoundStep>> LinearSys::reach_adaptive_sound(
    const cora::Tensor &x0, const cora::Tensor &G0, const cora::Tensor &uc, const cora::Tensor &GU,
    const AdaptiveSoundRequest &request, const std::optional<VerifyWeight> &weight) const {
    // the system and the weight, without specifications
    std::vector<Operand> fields = aux_zonotope_fields(A_, B_, C_, x0, G0, uc, GU, {});
    fields.pop_back();
    aux_weight_fields(fields, weight);
    // the horizon, the error bound and the grid
    std::vector<std::vector<int64_t>> skip;
    skip.reserve(request.skip.size());
    for (const auto &[from, to] : request.skip) {
        skip.push_back({from, to});
    }
    fields.push_back({"tFinal", request.t_final});
    fields.push_back({"error", request.error});
    fields.push_back({"levels", request.levels});
    fields.push_back({"skip", skip});
    fields.push_back({"maxTrials", request.max_trials});
    aux_curvature_field(fields, request.speed);
    // the steps, if there are any
    const std::optional<Reply> r =
        aux_ask_steps("linearSys.reachAdaptiveSound", fields, "a step of the finest level exceeds");
    if (!r) {
        return std::nullopt;
    }
    std::vector<AdaptiveSoundStep> out;
    for (const Reply &s : r->list("steps")) {
        out.push_back(aux_adaptive_step(s));
    }
    return out;
}

std::optional<std::vector<StandardSoundStep>> LinearSys::reach_standard_sound(
    const cora::Tensor &x0, const cora::Tensor &G0, const cora::Tensor &uc, const cora::Tensor &GU,
    const StandardSoundRequest &request, const std::optional<VerifyWeight> &weight) const {
    // the system without specifications, the weight and the options
    std::vector<Operand> fields = aux_zonotope_fields(A_, B_, C_, x0, G0, uc, GU, {});
    fields.pop_back();
    aux_weight_fields(fields, weight);
    fields.push_back({"timeStep", request.time_step});
    fields.push_back({"steps", request.steps});
    fields.push_back({"zonotopeOrder", request.zonotope_order});
    aux_curvature_field(fields, request.speed);
    const std::optional<Reply> r =
        aux_ask_steps("linearSys.reachStandardSound", fields, "a step has no enclosure");
    if (!r) {
        return std::nullopt;
    }
    // per step both output sets
    std::vector<StandardSoundStep> out;
    for (const Reply &s : r->list("steps")) {
        out.push_back(
            {aux_output_set(s.member("timeInterval")), aux_output_set(s.member("timePoint"))});
    }
    return out;
}


// The zonotope verification run -------------------------------------------------------------------

std::optional<bool>
LinearSys::verify_zonotope_run(const cora::Tensor &x0, const cora::Tensor &G0,
                               const cora::Tensor &uc, const cora::Tensor &GU,
                               const std::vector<VerifyZonotopeSpec> &specs,
                               const std::vector<std::vector<VerifyZonotopeGridStep>> &passes,
                               const std::vector<VerifyZonotopeWitness> &witnesses, double t_final,
                               const std::optional<VerifyWeight> &weight, bool speed,
                               std::vector<std::optional<VerifyWitnessBoxes>> *boxes) const {
    std::vector<Operand> fields = aux_zonotope_fields(A_, B_, C_, x0, G0, uc, GU, specs);
    if (boxes) {
        fields.push_back({"values", true});
    }
    // the passes' grids and the witnesses
    Json jp = Json::array();
    for (const std::vector<VerifyZonotopeGridStep> &grid : passes) {
        jp.push(aux_grid_json(grid));
    }
    Json jw = Json::array();
    for (const VerifyZonotopeWitness &w : witnesses) {
        jw.push(Json::object()
                    .set("spec", Json(w.spec))
                    .set("t", Wire(w.t).json)
                    .set("b", Tensor(w.b).to_json())
                    .set("beta", Tensor(w.beta).to_json()));
    }
    fields.push_back({"passes", Wire(jp, "")});
    fields.push_back({"witnesses", Wire(jw, "")});
    fields.push_back({"tFinal", t_final});
    aux_weight_fields(fields, weight);
    aux_curvature_field(fields, speed);
    // true, false, or null for undecided
    const Reply r = ask("linearSys.verifyZonotopeRun", fields);
    // per witness the boxes of its check, null where an enclosure is not computed
    if (boxes) {
        boxes->clear();
        for (const Reply &w : r.list("witnesses")) {
            if (w.is_null()) {
                boxes->emplace_back(std::nullopt);
                continue;
            }
            const auto end = [&](const char *box, const char *side) {
                return w.member(box).get<Tensor>(side).gather().data();
            };
            boxes->emplace_back(VerifyWitnessBoxes{end("x0", "lo"), end("x0", "hi"),
                                                   end("u0", "lo"), end("u0", "hi"), end("y", "lo"),
                                                   end("y", "hi")});
        }
    }
    const Reply v = r.member("verdict");
    if (v.is_null()) {
        return std::nullopt;
    }
    return r.get<bool>("verdict");
}


// The Krylov verification ------------------------------------------------------------------------

VerifyKrylovPass LinearSys::verify_krylov_pass(const cora::Tensor &x0, const cora::Tensor &G0,
                                               const cora::Tensor &uc, const cora::Tensor &GU,
                                               const std::vector<VerifyKrylovDirection> &dirs,
                                               int64_t groups, double dt0, int64_t halvings,
                                               int64_t steps, double eps,
                                               const std::optional<VerifyWeight> &cert) const {
    // the system, the initial set, the input in the state space
    std::vector<Operand> fields{
        {"A", A_}, {"x0", Tensor(x0)}, {"G0", Tensor(G0)}, {"uc", Tensor(uc)}, {"GU", Tensor(GU)}};
    // the directions, each {w, plan, limit, strict, group}
    Json jd = Json::array();
    for (const VerifyKrylovDirection &d : dirs) {
        Json plan = Json::array();
        for (const auto &[k, m] : d.plan) {
            plan.push(Json::array().push(Json(k)).push(Json(m)));
        }
        jd.push(Json::object()
                    .set("w", Tensor(d.w).to_json())
                    .set("plan", plan)
                    .set("limit", Wire(d.limit).json)
                    .set("strict", Json(d.strict))
                    .set("group", Json(d.group)));
    }
    fields.push_back({"dirs", Wire(jd, "")});
    fields.push_back({"groups", groups});
    fields.push_back({"timeStep", dt0});
    fields.push_back({"halvings", halvings});
    fields.push_back({"steps", steps});
    fields.push_back({"eps", eps});
    aux_weight_fields(fields, cert);
    const Reply r = ask("linearSys.verifyKrylovPass", fields);
    // the verdict, then per direction its windows and bounds (null: not computed)
    VerifyKrylovPass out;
    out.verified = r.get<bool>("verified");
    for (const Reply &d : r.list("dirs")) {
        VerifyKrylovDirectionResult res;
        if (!d.member("windows").is_null()) {
            std::vector<VerifyKrylovDirectionResult::Window> ws;
            for (const Reply &w : d.list("windows")) {
                ws.push_back({w.get<int64_t>("order"), w.get<double>("nu"), w.get<double>("err")});
            }
            res.windows = std::move(ws);
        }
        if (!d.member("bounds").is_null()) {
            res.bounds = d.get<std::vector<double>>("bounds");
        }
        out.dirs.push_back(std::move(res));
    }
    return out;
}


// The sound Krylov reach -------------------------------------------------------------------------

std::vector<Step>
LinearSys::reach_krylov_sound(const cora::Tensor &x0, const cora::Tensor &G0,
                              const cora::Tensor &uc, const cora::Tensor &GU,
                              const std::vector<std::vector<std::pair<int64_t, int64_t>>> &plans,
                              const std::optional<VerifyWeight> &cert, double eps, double time_step,
                              int64_t steps, int64_t order) const {
    // 1. the system, the initial set and the input set (only with B)
    std::vector<Operand> fields{{"A", A_}, {"x0", Tensor(x0)}, {"G0", Tensor(G0)}};
    if (B_) {
        fields.push_back({"B", *B_});
        fields.push_back({"uc", Tensor(uc)});
        fields.push_back({"GU", Tensor(GU)});
    }
    if (C_) {
        fields.push_back({"C", *C_});
    }
    // 2. the plan of every vector's windows, each [[order, steps], ...]
    Json jp = Json::array();
    for (const auto &plan : plans) {
        Json windows = Json::array();
        for (const auto &[k, m] : plan) {
            windows.push(Json::array().push(Json(k)).push(Json(m)));
        }
        jp.push(windows);
    }
    fields.push_back({"plans", Wire(jp, "")});
    // 3. the weight, the breakdown limit, the grid and the order
    aux_weight_fields(fields, cert);
    fields.push_back({"eps", eps});
    fields.push_back({"timeStep", time_step});
    fields.push_back({"steps", steps});
    fields.push_back({"zonotopeOrder", order});
    // 4. per step the set at its end and over it
    const Reply r = ask("linearSys.reachKrylovSound", fields);
    std::vector<Step> out;
    for (const Reply &s : r.list("steps")) {
        out.push_back({s.get<Zonotope>("timePoint"), s.get<Zonotope>("timeInterval")});
    }
    return out;
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
