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
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: the oracle client of CORALean's neurNetContrSys.reach and verify

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neur_net_contr_sys.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace cora::dynamics;
using namespace cora::tensor;

namespace cora::lean {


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
    for (const Operand &o : std::vector<Operand>{{"dt", dt_},
                                                 {"tFinal", t_final},
                                                 {"timeStep", alg.time_step},
                                                 {"taylorTerms", alg.taylor_terms},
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
