// support_vector - the point of a polytope that is farthest in a direction
//
// The best vertex of a vertex polytope; for halfspaces the solution of the linear program behind
// the value, which up to the tolerance of the solver lies in the polytope and attains the value,
// for a single direction. Where the value is Inf no point attains it: x is then infinite along d.
//
// Syntax:
//           auto [rho, x, factors] = P.support_vector(d);
//           auto [rho, x, factors] = P.support_vector(d, type);
//
// Inputs:
//           P - a polytope of dimension n
//           d - the direction (..., n)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           rho - the support function value (...)
//           x - the point (..., n) of P with d'x = rho
//           factors - none
//
// See also: support_function

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/cont_set/private/priv_direction_bounds.h"
#include "sets/polytope/private/priv.h"

#include <optional>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The vertex, a row of V, with the largest product with each direction (..., n); 0 without one.
Tensor aux_best_vertex(const Tensor &V, const Tensor &d) {
    if (V.size(-2) == 0) {
        return d.zeros_like();
    }
    const Tensor best = d.expand_dims(-2).matmul(V.matrix_transpose()).argmax(-1);
    return V.take(best.reshape({best.numel()}), 0).reshape(d.shape());
}

/// The solution of the linear program along one direction; infinite along d if it is unbounded.
Tensor aux_solution(const Polytope &P, const Tensor &d) {
    const Support best = priv_support(priv_host_h(P.constraints()), d.data(), true);
    if (best.status == Support::Status::unbounded) {
        return priv_infinite_point(d);
    }
    // the empty polytope has no point
    return best.x.empty() ? d.zeros_like() : Tensor::like(d, best.x, d.shape());
}

} // namespace


// ===========================================  MAIN  =========================================== //

SupportVector Polytope::support_vector_impl(const Tensor &d) const {
    // 1. the value, which checks the data and the direction
    const Tensor rho = support_function_impl(d);
    // 2. R^n: nothing bounds the point
    if (priv_is_fullspace(*this) && !is_v_rep()) {
        return {rho, priv_infinite_point(d), std::nullopt};
    }
    // 3. the best vertex, or the solution of the program
    return {rho, is_v_rep() ? aux_best_vertex(V_, d) : aux_solution(*this, d), std::nullopt};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
