// standard_steps - lean::standard_steps, the steps of "standard" of CORALean
//
// See also: lean/standard_steps.h, lean/request.h

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/standard_steps.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <optional>
#include <vector>

namespace cora::lean {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The operands of the request of the steps of the problem, the input solution if it has one.
std::vector<Operand> aux_operands(const StepsProblem &problem, int steps) {
    // 1. the sets and the matrices
    std::vector<Operand> operands{{"X0", Zonotope(problem.X0)},
                                  {"eAdt", Tensor(problem.e_adt)},
                                  {"F", Interval(problem.F)},
                                  {"steps", steps}};
    // 2. the input solution, the constant one as a column
    if (problem.input) {
        operands.push_back({"PU", Zonotope(problem.input->PU)});
        operands.push_back({"Pu", Tensor(problem.input->Pu.expand_dims(-1))});
        operands.push_back({"Cinput", Zonotope(problem.input->Cinput)});
    }
    return operands;
}

/// The sets of every step of the reply: the oracle's `R` over the step, `tp` at its end.
std::vector<StandardStep> aux_steps(const Reply &r) {
    std::vector<StandardStep> out;
    for (const Reply &s : r.list("steps")) {
        out.push_back({s.get<Zonotope>("R"), s.get<Zonotope>("tp")});
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<StandardStep> standard_steps(const StepsProblem &problem, int order, int steps) {
    // 1. the request with the order
    std::vector<Operand> operands = aux_operands(problem, steps);
    operands.push_back({"order", order});
    // 2. the sets of every step
    return aux_steps(ask("linearSys.standardSteps", operands));
}

std::vector<StandardStep> wrapping_free_steps(const StepsProblem &problem, int steps) {
    // 1. the sets of every step
    return aux_steps(ask("linearSys.wrappingFreeSteps", aux_operands(problem, steps)));
}

std::vector<Zonotope> block_step(const BlockStepProblem &block) {
    // 1. the powers of A with their weights
    Json list = Json::array();
    for (const auto &[power, weight] : block.terms) {
        list.push(Json::object()
                      .set("A", Tensor(power).to_json())
                      .set("w", Json(Tensor::encode(weight))));
    }
    // 2. the request: the sets, the step size and the matrices
    std::vector<Operand> operands{
        {"X", Zonotope(block.X)},      {"U", Zonotope(block.U)},
        {"u", Zonotope(block.u)},      {"dt", Wire(Json(Tensor::encode(block.dt)), "")},
        {"eAdt", Tensor(block.e_adt)}, {"terms", Wire(list, "")},
        {"rem", Interval(block.rem)},  {"F", Interval(block.F)},
        {"G", Interval(block.G)}};
    if (block.A_inv) {
        operands.push_back({"Ainv", Tensor(*block.A_inv)});
    }
    // 3. the eight sets
    std::vector<Zonotope> out;
    for (const Reply &s : ask("linearSys.blockStep", operands).list("sets")) {
        out.push_back(s.get<Zonotope>("Z"));
    }
    return out;
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
