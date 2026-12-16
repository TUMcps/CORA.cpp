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
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

#include <vector>

namespace cora::lean {


// ===========================================  MAIN  =========================================== //

std::vector<StandardStep> standard_steps(const cora::sets::Zonotope &X0, const cora::Tensor &e_adt,
                                         const cora::sets::Interval &F,
                                         const cora::sets::Zonotope &PU, const cora::Tensor &Pu,
                                         const cora::sets::Zonotope &Cinput, int order, int steps) {
    // 1. the request: the sets and the matrices, the input solution as a column
    const Reply r = ask("linearSys.standardSteps", {{"X0", Zonotope(X0)},
                                                    {"eAdt", Tensor(e_adt)},
                                                    {"F", Interval(F)},
                                                    {"PU", Zonotope(PU)},
                                                    {"Pu", Tensor(Pu.expand_dims(-1))},
                                                    {"Cinput", Zonotope(Cinput)},
                                                    {"order", order},
                                                    {"steps", steps}});
    // 2. the sets of every step
    std::vector<StandardStep> out;
    for (const Reply &s : r.list("steps")) {
        out.push_back({s.get<Zonotope>("R"), s.get<Zonotope>("tp")});
    }
    return out;
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
