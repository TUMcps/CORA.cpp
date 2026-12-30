// lin_param_input - lean::lin_param_input, the input solution of a linear parametric system
//
// See also: lean/lin_param_input.h, lean/request.h

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   25-December-2026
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

/// The operands of the inputs, the step and the order.
std::vector<Operand> aux_operands(const LinParamInputs &in) {
    std::vector<Operand> operands{{"c", Tensor(in.c.expand_dims(-1))},
                                  {"U", Zonotope(in.U)},
                                  {"uTrans", Tensor(in.u_trans.expand_dims(-1))},
                                  {"r", Wire(Json(Tensor::encode(in.r)), "")},
                                  {"order", in.order}};
    if (in.B) {
        operands.push_back({"B", Tensor(*in.B)});
    }
    return operands;
}

/// The operands of a mixed series: also A and the two orders.
std::vector<Operand> aux_operands(const LinParamMixedProblem &problem) {
    std::vector<Operand> operands = aux_operands(problem.inputs);
    operands.push_back({"A", Wire(MatZonotope(problem.A).to_json(), "")});
    operands.push_back({"taylorTerms", problem.taylor_terms});
    operands.push_back({"intermediateTerms", problem.intermediate_terms});
    return operands;
}

/// The three sets and the mapping of a reply.
LinParamInputAnswer aux_answer(const Reply &r) {
    return {r.get<Zonotope>("Z"), r.get<Zonotope>("trans"), r.get<Zonotope>("correction"),
            r.get<Interval>("F")};
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinParamInputAnswer lin_param_input(const LinParamInputProblem &problem) {
    std::vector<Operand> operands = aux_operands(problem.inputs);
    operands.push_back({"A", Wire(MatZonotope(problem.A).to_json(), "")});
    operands.push_back({"taylorTerms", problem.taylor_terms});
    return aux_answer(ask("linParamSys.inputSeries", operands));
}

LinParamInputAnswer lin_param_input_varying(const LinParamMixedProblem &problem) {
    return aux_answer(ask("linParamSys.inputSeriesVarying", aux_operands(problem)));
}

LinParamInputAnswer lin_param_input_const(const LinParamMixedProblem &problem) {
    return aux_answer(ask("linParamSys.inputSeriesConst", aux_operands(problem)));
}

LinParamInputAnswer lin_param_input_supplied(const LinParamSuppliedProblem &problem) {
    std::vector<Operand> operands = aux_operands(problem.inputs);
    // the series as it is supplied: powers, remainder and norm
    Json zono_powers = Json::array(), int_powers = Json::array();
    for (const cora::sets::Zonotope &P : problem.zono_powers) {
        zono_powers.push(MatZonotope(P).to_json());
    }
    for (const cora::sets::Interval &P : problem.int_powers) {
        int_powers.push(Interval(P).to_json());
    }
    operands.push_back({"zonoPowers", Wire(zono_powers, "")});
    operands.push_back({"intPowers", Wire(int_powers, "")});
    operands.push_back({"rem", Interval(problem.remainder)});
    operands.push_back({"normA", Wire(Json(Tensor::encode(problem.norm_A)), "")});
    return aux_answer(ask("linParamSys.inputSeriesSupplied", operands));
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
