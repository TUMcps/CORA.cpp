// lin_param_input - lean::lin_param_input, the input solution of a linear parametric system
//
// See also: lean/lin_param_input.h, lean/request.h

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/lin_param_input.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/mat_zonotope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

#include <vector>

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A list of doubles on the wire, each as its exact text.
Json aux_list(const std::vector<double> &values) {
    Json list = Json::array();
    for (const double x : values) {
        list.push(Json(Tensor::encode(x)));
    }
    return list;
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinParamInputAnswer lin_param_input(const LinParamInputProblem &problem) {
    // 1. the powers of the series
    Json zono_powers = Json::array(), int_powers = Json::array();
    for (const cora::sets::Zonotope &P : problem.zono_powers) {
        zono_powers.push(MatZonotope(P).to_json());
    }
    for (const cora::sets::Interval &P : problem.int_powers) {
        int_powers.push(Interval(P).to_json());
    }
    // 2. the request: the system, the inputs, the series and the weights
    std::vector<Operand> operands{{"c", Tensor(problem.c.expand_dims(-1))},
                                  {"U", Zonotope(problem.U)},
                                  {"uTrans", Tensor(problem.u_trans.expand_dims(-1))},
                                  {"zonoPowers", Wire(zono_powers, "")},
                                  {"intPowers", Wire(int_powers, "")},
                                  {"rem", Interval(problem.remainder)},
                                  {"r", Wire(Json(Tensor::encode(problem.r)), "")},
                                  {"fact", Wire(aux_list(problem.fact), "")},
                                  {"lowers", Wire(aux_list(problem.lowers), "")},
                                  {"phi", Wire(Json(Tensor::encode(problem.phi)), "")},
                                  {"normA", Wire(Json(Tensor::encode(problem.norm_A)), "")},
                                  {"holds", problem.holds},
                                  {"order", problem.order}};
    if (problem.B) {
        operands.push_back({"B", Tensor(*problem.B)});
    }
    // 3. the three sets
    const Reply r = ask("linParamSys.inputSeries", operands);
    return {r.get<Zonotope>("Z"), r.get<Zonotope>("trans"), r.get<Zonotope>("correction")};
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
