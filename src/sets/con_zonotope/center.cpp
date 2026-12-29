// center - a point of a constrained zonotope near its middle
//
// Without constraints the center is c. With constraints it is c + G x, where x is the Chebyshev
// center of the factor set {|x|_inf <= 1, A x = b}, taken in the null space of A if the set is
// full-dimensional. An empty set gives NaN. Not a batch if there are constraints. A failed linear
// program is Error::solver_issue. While the programs are checked (linprog_checked), the point is
// proved to lie in the set up to rounding (priv_points_proved).
//
// Syntax:
//           c = cz.center();
//
// Inputs:
//           cz - constrained zonotope of dimension n
//
// Outputs:
//           c - the point (batch..., n)
//
// See also: interval, is_full_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Adrian Kulmburg
// CORA: contSet/@conZonotope/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "global/blocks.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_require_proved.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The point c + G x of the factors x, which are host numbers.
Tensor aux_point(const ConZonotope &cz, const std::vector<double> &x) {
    const Tensor factors = Tensor::like(cz.c().expand_dims(-1), x, {int64_t(x.size()), 1});
    return cz.c().expand_dims(-1) + cz.generators().matrix_transpose().matmul(factors);
}

/// The Chebyshev center of the factors in a set with a flat image: the unit box and the equalities.
Tensor aux_center_flat(const ConZonotope &cz, const HostConZonotope &H) {
    const auto x = H.factors.chebyshev_center();
    if (!x) {
        CORA_FAIL(Error::solver_issue, "the linear program of the center failed");
    }
    return aux_point(cz, *x);
}

/// The Chebyshev center in the null space of A for a full-dimensional set, mapped back.
Tensor aux_center_full(const ConZonotope &cz) {
    const Tensor &A = cz.A();
    const Tensor N = null_space(A);
    // no free direction: the factors are the solution of A x = b
    if (N.shape().back() == 0) {
        return cz.c().expand_dims(-1) +
               cz.generators().matrix_transpose().matmul(A.lstsq(priv_b_column(cz)));
    }
    const Tensor x0 = A.pinv().matmul(priv_b_column(cz));
    const int64_t k = N.shape().back();
    // |x| <= 1 for x = N y + x0 is [N; -N] y <= [1 - x0; 1 + x0], a polytope of the y
    const Polytope Y(Tensor::concat({N, -N}, -2),
                     Tensor::concat({x0.ones_like() - x0, x0.ones_like() + x0}, -2).squeeze(-1));
    constexpr double kInf = std::numeric_limits<double>::infinity();
    const auto y = Y.linear_programs(std::vector<double>(std::size_t(k), -kInf),
                                     std::vector<double>(std::size_t(k), kInf))
                       .chebyshev_center();
    if (!y) {
        CORA_FAIL(Error::solver_issue, "the linear program of the center failed");
    }
    const Tensor x = N.matmul(Tensor::like(N, *y, {k, 1})) + x0;
    return cz.c().expand_dims(-1) + cz.generators().matrix_transpose().matmul(x);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ConZonotope::center_impl() const {
    // 1. no constraint: the center
    if (A().shape()[A().ndim() - 2] == 0) {
        return c_;
    }
    // 2. the set on the host
    const HostConZonotope H = priv_host_con_zonotope(*this);
    // 3. an empty set has no center
    if (priv_is_empty(H)) {
        return c_.full_like(c_.shape(), std::numeric_limits<double>::quiet_NaN());
    }
    // 4. the products run on columns
    Tensor center =
        (is_full_dim() ? aux_center_full(*this) : aux_center_flat(*this, H)).squeeze(-1);
    // 5. checked: a point of the set
    priv_require_proved([&] { return priv_points_proved(H, center); });
    return center;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
