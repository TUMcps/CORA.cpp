// support_function - the support function of a polytope
//
//                    rho = max_{x in P} d'x
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
//
// A vertex polytope takes the largest dot product with its vertices (-Inf without vertices). A
// halfspace polytope solves a linear program (-Inf if empty, Inf if unbounded in the direction);
// the direction must then be a single vector. R^n has Inf along every direction but zero, where the
// supremum of 0'x is 0.
//
// Syntax:
//           rho = P.support_function(d);
//           rho = P.support_function(d, type);
//
// Inputs:
//           P - polytope of dimension n
//           d - direction (..., n)
//           type - which end of the values, optional:
//             "upper" (default)   the largest value
//             "lower"             the least value
//
// Outputs:
//           rho - the maximum (...)
//
// See also: Polytope::interval, Polytope::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/supportFunc_.m
// CORA: contSet/@polytope/private/priv_supportFunc.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/polytope/private/priv.h"

#include <limits>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// The supremum over R^n: Inf unless the direction is zero.
Tensor aux_fullspace(const Tensor &d) {
    const Tensor value = d.abs().max(-1);
    return Tensor::where(value.greater(value.zeros_like()), value.ones_like() * kInf,
                         value.zeros_like());
}

/// The largest dot product of the direction (..., n) with the vertices, the rows of V.
Tensor aux_vertices(const Tensor &V, const Tensor &d) {
    Shape shape = d.shape();
    shape.pop_back();
    if (V.size(-2) == 0) {
        return d.full_like(shape, -kInf);
    }
    // d' V' on columns, a fixed order of the product
    return d.expand_dims(-2).matmul(V.matrix_transpose()).max(-1).squeeze(-1);
}

/// The value of the linear program along a single direction.
Tensor aux_program(const Polytope &P, const Tensor &d) {
    if (d.ndim() != 1) {
        CORA_FAIL(Error::not_supported, "a linear program per direction: it "
                                        "supports a single direction for halfspaces");
    }
    const HostH H = priv_host_h(P.constraints());
    return priv_vector_tensor(P.A(), {priv_support(H, d.data(), true).value});
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Polytope::support_function_impl(const Tensor &d) const {
    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    priv_check_direction(d);
    // 2. R^n answers without a program, the vertices by their dot products
    if (priv_is_fullspace(*this) && !is_v_rep()) {
        return aux_fullspace(d);
    }
    // 3. vertices
    if (is_v_rep()) {
        return aux_vertices(V_, d);
    }
    // 4. the program
    return aux_program(*this, d).reshape(Shape{});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
