// expm_one_param_series - lean::expm_one_param_series, the series of one parameter of CORALean
//
// See also: lean/expm_one_param_series.h, lean/request.h

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/expm_one_param_series.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"

#include <optional>
#include <string>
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

/// A matrix zonotope of the reply: its center and generators.
SeriesSet aux_set(const Reply &r) {
    SeriesSet out{r.get<Tensor>("c"), {}};
    for (const Reply &g : r.list("G")) {
        out.G.push_back(g.get<Tensor>("M"));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ExpmOneParamSeries expm_one_param_series(const ExpmOneParamProblem &problem) {
    // 1. the request: the matrices, the step and the weights, the input if there is one
    std::vector<Operand> operands{{"C", Tensor(problem.C)},
                                  {"G", Tensor(problem.G)},
                                  {"r", Wire(Json(Tensor::encode(problem.r)), "")},
                                  {"order", problem.order},
                                  {"rp", Wire(aux_list(problem.rp), "")},
                                  {"fk", Wire(aux_list(problem.fk), "")}};
    if (problem.input) {
        operands.push_back({"c", Tensor(problem.input->first)});
        operands.push_back({"g", Tensor(problem.input->second)});
    }
    const Reply r = ask("matZonotope.expmOneParamSeries", operands);
    // 2. the sets of the reply
    ExpmOneParamSeries out;
    out.enclosure = aux_set(r.member("enclosure"));
    if (const Reply rem = r.member("remainder"); !rem.is_null()) {
        out.remainder = r.get<Interval>("remainder");
    }
    for (const Reply &p : r.list("powers")) {
        out.powers.push_back(aux_set(p));
    }
    if (const Reply in = r.member("input"); !in.is_null()) {
        out.input = aux_set(in);
    }
    return out;
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
