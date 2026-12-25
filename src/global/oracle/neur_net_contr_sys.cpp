// neur_net_contr_sys - lean::NeurNetContrSys, the closed loop of a nonlinear plant by CORALean
//
// The plant goes as the tree of its expressions (its inputs u_0 ... the network's first, then the
// external ones), the network as its layers; CORALean joins, steps and projects.
//
// Syntax:
//           lean::NeurNetContrSys loop(plant, layers, 1, dt);
//           sets = loop.reach(X0, U, t_final, alg);
//
// Inputs:
//           plant - the open-loop plant
//           layers - the layers of the network
//           controls - the number of inputs of the plant that the network drives
//           dt - the control period
//           X0 - the initial set, a zonotope
//           U - the set of the external inputs, or none
//           t_final - the final time
//           alg - the algorithm of the plant's steps, with its error loop
//
// Outputs:
//           sets - the state sets at the ends of the control periods, none if the oracle refuses
//             the run
//
// See also: lean/nonlinear_sys.cpp, lean/neural_network.cpp

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       13-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the oracle client of the closed loops of CORALean (neurNetContrSys.*)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neur_net_contr_sys.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/neur_net_contr_sys/private/priv_time_grid.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace cora::dynamics;
using namespace cora::tensor;

namespace cora::lean {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The numbers as a vector of the wire.
CORA_FROM_NUMBERS Tensor aux_column(const std::vector<double> &v) {
    return Tensor(cora::Tensor::from_data(v, {int64_t(v.size())}));
}
/// The specifications in the wire form, and the dtype of their values.
Wire aux_specs(const std::vector<ClosedLoopSpec> &specs) {
    Json list = Json::array();
    std::string dtype;
    for (const ClosedLoopSpec &s : specs) {
        const Tensor A(s.A), b(s.b);
        dtype = A.dtype();
        Json set = Json::object();
        set.set("A", A.to_json()).set("b", b.to_json());
        Json item = Json::object();
        item.set("set", std::move(set)).set("kind", s.kind);
        if (s.window) {
            Json window = Json::object();
            window.set("lo", Tensor::encode(s.window->first))
                .set("hi", Tensor::encode(s.window->second));
            item.set("window", std::move(window));
        }
        list.push(std::move(item));
    }
    return Wire(std::move(list), dtype);
}

/// The reply of verifyReach and verifyReachPoly.
ClosedLoopReachVerdict aux_verdict(const Reply &r) {
    ClosedLoopReachVerdict out{r.get<bool>("verified"), r.get<int64_t>("reached"), {}};
    for (const Reply &box : r.list("leaves")) {
        out.leaves.emplace_back(box.get<Tensor>("lo").gather(), box.get<Tensor>("hi").gather());
    }
    return out;
}

/// The period, the horizon and the step sizes of the loop up to it: as CORA.cpp takes them.
std::vector<Operand> aux_grid(double dt, double t_final, double h) {
    const cora::dynamics::PeriodSteps grid = cora::dynamics::priv_period_steps(dt, t_final, h);
    std::vector<Operand> request = {
        {"dt", dt}, {"tFinal", t_final}, {"timeSteps", aux_column(grid.step)}};
    if (!grid.rest.empty()) {
        request.push_back({"lastSteps", aux_column(grid.rest)});
    }
    return request;
}

} // namespace


// ===========================================  MAIN  =========================================== //

NeurNetContrSys::NeurNetContrSys(const cora::dynamics::NonlinearSys &plant,
                                 std::vector<NnLayer> layers, int64_t controls, double dt)
    : n_(plant.dim()), m_(controls), external_(plant.input_dim() - controls), dt_(dt),
      layers_(std::move(layers)) {
    f_ = Json::array();
    for (const Expr &e : plant.expressions()) {
        f_.push(Json::parse(e.to_json(int(n_), [](double x) { return Tensor::encode(x); })));
    }
}

std::optional<ClosedLoopReach> NeurNetContrSys::reach(const Zonotope &X0,
                                                      const std::optional<Zonotope> &U,
                                                      double t_final, const alg::Linearization &alg,
                                                      const std::string &poly_method) const {
    // the network in wire form, then the plant, the sets and the options of the run
    std::string dtype;
    const Json layers = layers_json(layers_, dtype);
    std::vector<Operand> request = {{"n", n_},
                                    {"m", m_},
                                    {"mExt", external_},
                                    {"f", Wire(f_, "")},
                                    {"p", 53},
                                    {"layers", Wire(layers, dtype)},
                                    {"poly_method", poly_method},
                                    {"X0", X0}};
    if (U) {
        request.push_back({"U", *U});
    }
    // the period, the horizon and the options of the plant's steps, with every step's sets
    for (const Operand &o : aux_grid(dt_, t_final, alg.time_step)) {
        request.push_back(o);
    }
    for (const Operand &o : std::vector<Operand>{{"taylorTerms", alg.taylor_terms},
                                                 {"zonotopeOrder", alg.zonotope_order},
                                                 {"sets", true}}) {
        request.push_back(o);
    }
    if (alg.linear_step == alg::LinearStep::closed_form) {
        request.push_back({"linearStep", "closedForm"});
    }
    // a refused run is an error of the oracle: no sets
    try {
        const Reply r = ask("neurNetContrSys.reach", request);
        return ClosedLoopReach{r.get<std::vector<Zonotope>>("timePoint"),
                               r.get<std::vector<Zonotope>>("timeInterval"),
                               r.get<std::vector<Zonotope>>("stepPoint")};
    } catch (const std::runtime_error &) {
        return std::nullopt;
    }
}


// The loop on polynomial zonotopes ----------------------------------------------------------------

std::optional<ClosedLoopPolyReach>
NeurNetContrSys::reach_poly(const PolyZonotope &X0, const std::optional<Zonotope> &U,
                            double t_final, const alg::Linearization &alg,
                            const std::string &poly_method,
                            const std::string &regression_error) const {
    // the network in wire form, then the plant, the sets and the options of the run
    std::string dtype;
    const Json layers = layers_json(layers_, dtype);
    std::vector<Operand> request = {{"n", n_},
                                    {"m", m_},
                                    {"mExt", external_},
                                    {"f", Wire(f_, "")},
                                    {"p", 53},
                                    {"layers", Wire(layers, dtype)},
                                    {"poly_method", poly_method},
                                    {"X0", X0}};
    if (!regression_error.empty()) {
        request.push_back({"regression_error", regression_error});
    }
    if (U) {
        request.push_back({"U", *U});
    }
    // the step sizes up to the horizon and the options of the plant's steps
    for (const Operand &o : aux_grid(dt_, t_final, alg.time_step)) {
        request.push_back(o);
    }
    for (const Operand &o : std::vector<Operand>{{"taylorTerms", alg.taylor_terms},
                                                 {"zonotopeOrder", alg.zonotope_order},
                                                 {"tensorOrder", alg.tensor_order}}) {
        request.push_back(o);
    }
    // the orders of the reductions are for tensor order 3 alone
    if (alg.tensor_order == 3) {
        request.push_back({"errorOrder", alg.error_order});
        request.push_back({"intermediateOrder", alg.intermediate_order});
    }
    // a refused run is an error of the oracle: no sets
    try {
        const Reply r = ask("neurNetContrSys.reachPoly", request);
        return ClosedLoopPolyReach{r.get<std::vector<PolyZonotope>>("timeInterval"),
                                   r.get<std::vector<PolyZonotope>>("timePoint")};
    } catch (const std::runtime_error &) {
        return std::nullopt;
    }
}


// Verify by the reach -----------------------------------------------------------------------------

std::vector<Operand>
NeurNetContrSys::verify_request(const std::optional<Zonotope> &U,
                                const std::vector<ClosedLoopSpec> &specs, int64_t depth,
                                const std::vector<int64_t> &cuts, const std::string &poly_method,
                                const Json &layers, const std::string &dtype) const {
    // the cuts as a list of numbers
    Json cut_list = Json::array();
    for (const int64_t d : cuts) {
        cut_list.push(d);
    }
    // the plant, the network, the specifications and the splits
    std::vector<Operand> request = {{"n", n_},
                                    {"m", m_},
                                    {"mExt", external_},
                                    {"f", Wire(f_, "")},
                                    {"p", 53},
                                    {"layers", Wire(layers, dtype)},
                                    {"poly_method", poly_method},
                                    {"specs", aux_specs(specs)},
                                    {"depth", depth},
                                    {"cuts", Wire(cut_list, "")}};
    if (U) {
        request.push_back({"U", *U});
    }
    return request;
}

ClosedLoopReachVerdict NeurNetContrSys::verify(const Zonotope &X0, const std::optional<Zonotope> &U,
                                               double t_final, const alg::Linearization &alg,
                                               const std::vector<ClosedLoopSpec> &specs,
                                               int64_t depth, const std::vector<int64_t> &cuts,
                                               const std::string &poly_method) const {
    // the network in wire form, then the common operands
    std::string dtype;
    const Json layers = layers_json(layers_, dtype);
    std::vector<Operand> request =
        verify_request(U, specs, depth, cuts, poly_method, layers, dtype);
    // the initial set and the options of the run
    for (const Operand &o : aux_grid(dt_, t_final, alg.time_step)) {
        request.push_back(o);
    }
    for (const Operand &o : std::vector<Operand>{{"X0", X0},
                                                 {"taylorTerms", alg.taylor_terms},
                                                 {"zonotopeOrder", alg.zonotope_order}}) {
        request.push_back(o);
    }
    if (alg.linear_step == alg::LinearStep::closed_form) {
        request.push_back({"linearStep", "closedForm"});
    }
    return aux_verdict(ask("neurNetContrSys.verifyReach", request));
}

ClosedLoopFalsification
NeurNetContrSys::falsify(const cora::Tensor &lo, const cora::Tensor &hi, const cora::Tensor &x0,
                         const std::optional<cora::Tensor> &u, double t_final,
                         const alg::Linearization &alg, const std::vector<ClosedLoopSpec> &specs,
                         const std::string &poly_method,
                         const std::optional<std::pair<cora::Tensor, cora::Tensor>> &u_box) const {
    // the network in wire form, then the plant, the states as columns and the options
    std::string dtype;
    const Json layers = layers_json(layers_, dtype);
    std::vector<Operand> request = {{"n", n_},
                                    {"m", m_},
                                    {"mExt", external_},
                                    {"f", Wire(f_, "")},
                                    {"p", 53},
                                    {"layers", Wire(layers, dtype)},
                                    {"poly_method", poly_method},
                                    {"lo", Tensor(lo.expand_dims(-1))},
                                    {"hi", Tensor(hi.expand_dims(-1))},
                                    {"x0", Tensor(x0.expand_dims(-1))},
                                    {"specs", aux_specs(specs)}};
    // the input, the grid of the steps and the options of the reach
    if (u) {
        request.push_back({"u", Tensor(u->expand_dims(-1))});
    }
    // the box of the input set, which the input must lie in
    if (u_box) {
        request.push_back({"u_lo", Tensor(u_box->first.expand_dims(-1))});
        request.push_back({"u_hi", Tensor(u_box->second.expand_dims(-1))});
    }
    for (const Operand &o : aux_grid(dt_, t_final, alg.time_step)) {
        request.push_back(o);
    }
    // the orders and the linear step
    for (const Operand &o : std::vector<Operand>{{"taylorTerms", alg.taylor_terms},
                                                 {"zonotopeOrder", alg.zonotope_order}}) {
        request.push_back(o);
    }
    if (alg.linear_step == alg::LinearStep::closed_form) {
        request.push_back({"linearStep", "closedForm"});
    }
    // whether the violation is shown, and when
    const Reply r = ask("neurNetContrSys.falsifyReach", request);
    ClosedLoopFalsification out;
    out.falsified = r.get<bool>("falsified");
    if (out.falsified) {
        out.time = r.get<std::string>("time");
    }
    return out;
}

ClosedLoopReachVerdict NeurNetContrSys::verify_poly(const PolyZonotope &X0,
                                                    const std::optional<Zonotope> &U,
                                                    double t_final, const alg::Linearization &alg,
                                                    const std::vector<ClosedLoopSpec> &specs,
                                                    int64_t depth, const std::vector<int64_t> &cuts,
                                                    const std::string &poly_method,
                                                    const std::string &regression_error) const {
    // the network in wire form, then the common operands
    std::string dtype;
    const Json layers = layers_json(layers_, dtype);
    std::vector<Operand> request =
        verify_request(U, specs, depth, cuts, poly_method, layers, dtype);
    if (!regression_error.empty()) {
        request.push_back({"regression_error", regression_error});
    }
    // the initial set, the steps and the orders of the run
    for (const Operand &o : aux_grid(dt_, t_final, alg.time_step)) {
        request.push_back(o);
    }
    for (const Operand &o : std::vector<Operand>{{"X0", X0},
                                                 {"taylorTerms", alg.taylor_terms},
                                                 {"zonotopeOrder", alg.zonotope_order},
                                                 {"tensorOrder", alg.tensor_order}}) {
        request.push_back(o);
    }
    if (alg.tensor_order == 3) {
        request.push_back({"errorOrder", alg.error_order});
        request.push_back({"intermediateOrder", alg.intermediate_order});
    }
    return aux_verdict(ask("neurNetContrSys.verifyReachPoly", request));
}


// The switched loop -------------------------------------------------------------------------------

std::optional<SwitchedReach> reach_switched(const SwitchedLoop &loop, const PolyZonotope &X0,
                                            int64_t advisory, int steps,
                                            const std::string &poly_method) {
    // the networks, one list of layers per advisory
    std::string dtype;
    Json nets = Json::array();
    for (const std::vector<NnLayer> &layers : loop.nets) {
        nets.push(layers_json(layers, dtype));
    }
    // the bounds per advisory, an infinite side left out
    Json comply = Json::array();
    for (const std::optional<std::pair<double, double>> &bounds : loop.comply) {
        if (!bounds) {
            comply.push(Json());
            continue;
        }
        Json j = Json::object();
        if (std::isfinite(bounds->first)) {
            j.set("lo", Tensor::encode(bounds->first));
        }
        if (std::isfinite(bounds->second)) {
            j.set("hi", Tensor::encode(bounds->second));
        }
        comply.push(std::move(j));
    }
    // a refused run is an error of the oracle: no sets
    try {
        const Reply r = ask("neurNetContrSys.reachSwitched", {{"n", loop.d.numel()},
                                                              {"nets", Wire(nets, dtype)},
                                                              {"poly_method", poly_method},
                                                              {"A", Tensor(loop.A)},
                                                              {"d", Tensor(loop.d)},
                                                              {"b", Tensor(loop.b)},
                                                              {"act", Tensor(loop.act)},
                                                              {"comply", Wire(comply, "")},
                                                              {"watch", loop.watch},
                                                              {"X0", X0},
                                                              {"advisory", advisory},
                                                              {"steps", steps}});
        return SwitchedReach{r.get<std::vector<PolyZonotope>>("timePoint"),
                             r.get<std::vector<int64_t>>("advisories")};
    } catch (const std::runtime_error &) {
        return std::nullopt;
    }
}


// Verify ------------------------------------------------------------------------------------------

ClosedLoopVerifyRun verify_closed_loop(const cora::Tensor &lo, const cora::Tensor &hi,
                                       const std::string &rule, int64_t depth,
                                       const std::vector<std::vector<std::vector<bool>>> &violates,
                                       const std::vector<bool> &verdicts,
                                       const std::vector<cora::Tensor> &sens) {
    // the checks of the runs, per step and specification
    Json runs = Json::array();
    for (const std::vector<std::vector<bool>> &step : violates) {
        Json specs = Json::array();
        for (const std::vector<bool> &flags : step) {
            Json row = Json::array();
            for (const bool f : flags) {
                row.push(f);
            }
            specs.push(std::move(row));
        }
        runs.push(std::move(specs));
    }
    // the sensitivities, a matrix each
    const Tensor box_lo(lo), box_hi(hi);
    Json matrices = Json::array();
    for (const cora::Tensor &S : sens) {
        matrices.push(Tensor(S).to_json());
    }
    const Reply r = ask("neurNetContrSys.verify", {{"n", lo.numel()},
                                                   {"lo", box_lo},
                                                   {"hi", box_hi},
                                                   {"rule", rule},
                                                   {"depth", depth},
                                                   {"violates", Wire(runs, "")},
                                                   {"verdicts", Wire(verdicts)},
                                                   {"sens", Wire(matrices, box_lo.dtype())}});
    // the verdict, the counts and the boxes
    ClosedLoopVerifyRun run{r.get<std::vector<int64_t>>("violation"),
                            r.get<bool>("falsified"),
                            r.get<bool>("verified"),
                            r.get<int64_t>("reached"),
                            r.get<int64_t>("verified_pieces"),
                            r.get<int64_t>("max_splits"),
                            {},
                            {},
                            r.get<std::vector<int64_t>>("cuts")};
    for (const Reply &b : r.list("boxes")) {
        run.pieces.emplace_back(b.get<Tensor>("lo").gather(), b.get<Tensor>("hi").gather());
    }
    for (const Reply &b : r.list("leaves")) {
        run.leaves.emplace_back(b.get<Tensor>("lo").gather(), b.get<Tensor>("hi").gather());
    }
    return run;
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
