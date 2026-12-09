// zonotope - a zonotope that contains a constrained zonotope
//
// Method "nullSpace" solves the constraints for a particular solution p and a basis T of the null
// space of A: the factors are p + T y, y ranges over an interval found by a linear program per
// bound, and the zonotope is the image of that interval. Method "reduce" reduces the set to about n
// + 1 generators per dimension (Girard) and drops the constraints. A set without constraints is its
// zonotope. An empty set is Error::empty_set, there is no empty zonotope. Not a batch.
//
// Syntax:
//           Z = cz.zonotope();
//           Z = cz.zonotope(method);
//
// Inputs:
//           cz - constrained zonotope, not a batch
//           method - how the constraints are removed (optional):
//             "nullSpace" (default)   the range of the free factors
//             "reduce"                Girard's reduction of the lifted set
//
// Outputs:
//           Z - a zonotope that contains the set
//
// See also: zono_bundle, polytope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cont_set/con_zonotope/private/priv.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "global/blocks.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The range [lb, ub] of y_i for every i over the null space coordinates y of the factors p + T y
/// with |p + T y|_inf <= 1; the rows are the bounds -T y <= 1 + p and T y <= 1 - p.
std::pair<std::vector<double>, std::vector<double>> aux_ranges(const Tensor &T, const Tensor &p) {
    // the rows [T; -T] y <= [1 - p; 1 + p] keep every factor in [-1, 1]
    const int64_t m = T.shape()[0], k = T.shape()[1];
    const std::vector<double> t = T.data(), q = p.data();
    LinProg lp;
    lp.n = int(k);
    lp.Aineq.resize(std::size_t(2 * m * k));
    lp.bineq.resize(std::size_t(2 * m));
    for (int64_t i = 0; i < m; ++i) {
        lp.bineq[std::size_t(i)] = 1.0 - q[std::size_t(i)];
        lp.bineq[std::size_t(m + i)] = 1.0 + q[std::size_t(i)];
        for (int64_t j = 0; j < k; ++j) {
            lp.Aineq[std::size_t(i * k + j)] = t[std::size_t(i * k + j)];
            lp.Aineq[std::size_t((m + i) * k + j)] = -t[std::size_t(i * k + j)];
        }
    }
    // each bound is a linear program: the least and the largest value of y_j
    std::vector<double> lb(static_cast<std::size_t>(k)), ub(static_cast<std::size_t>(k));
    for (int64_t j = 0; j < k; ++j) {
        lp.f.assign(std::size_t(k), 0.0);
        lp.f[std::size_t(j)] = 1.0;
        lb[std::size_t(j)] = linprog(lp).fval;
        lp.f[std::size_t(j)] = -1.0;
        ub[std::size_t(j)] = -linprog(lp).fval;
    }
    return {lb, ub};
}

/// The zonotope of the null space method: the factors p + T y with y in an interval.
Zonotope aux_null_space(const ConZonotope &cz) {
    const Tensor &c = cz.c().expand_dims(-1), &G = cz.generators().matrix_transpose();
    const Tensor p = cz.A().pinv().matmul(priv_b_column(cz)), T = null_space(cz.A());
    const int64_t k = T.shape()[1];
    const auto [lb, ub] = aux_ranges(T, p);
    // an interval of one point (up to rounding) is that point, by the relative spread test
    double spread = 0.0, size = 0.0;
    std::vector<double> mid(static_cast<std::size_t>(k)), rad(static_cast<std::size_t>(k));
    for (int64_t j = 0; j < k; ++j) {
        spread +=
            (ub[std::size_t(j)] - lb[std::size_t(j)]) * (ub[std::size_t(j)] - lb[std::size_t(j)]);
        size += ub[std::size_t(j)] * ub[std::size_t(j)];
    }
    const bool point =
        std::sqrt(spread) / (size == 0.0 ? 1.0 : std::sqrt(size)) < numerics::kNullSpaceSpread;
    for (int64_t j = 0; j < k; ++j) {
        mid[std::size_t(j)] = 0.5 * (ub[std::size_t(j)] + lb[std::size_t(j)]);
        rad[std::size_t(j)] = point ? 0.0 : 0.5 * (ub[std::size_t(j)] - lb[std::size_t(j)]);
    }
    const Tensor center = Tensor::like(c, mid, {k, 1}), radius = Tensor::like(c, rad, {1, k});
    const Tensor offset = p + T.matmul(center);
    return Zonotope((c + G.matmul(offset)).squeeze(-1),
                    (G.matmul(T.multiply(radius))).matrix_transpose());
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::zonotope are wrong.
void aux_check_inputs(const std::string &method, const Tensor &c) {
    if (!(method == "nullSpace" || method == "reduce")) {
        CORA_FAIL(Error::wrong_value,
                  "zonotope: the method must be 'nullSpace' or 'reduce', got '" + method + "'");
    }
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("zonotope: it supports a single set, not a batch"));
    }
}

/// Fails if the set is empty: CORA.cpp has no empty zonotope.
void aux_require_points(const ConZonotope &self) {
    if (priv_is_empty(priv_host_con_zonotope(self))) {
        CORA_FAIL(Error::empty_set,
                  std::string("zonotope: the set is empty and CORA.cpp has no empty zonotope"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope ConZonotope::zonotope(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, c_);
    }

    // 1. no constraint: the zonotope as it is
    if (A().shape()[A().ndim() - 2] == 0) {
        return Zonotope(c_, G_);
    }
    // 2. a set without points has no zonotope
    aux_require_points(*this);
    // 3. the null space of the constraints
    if (method == "nullSpace") {
        return aux_null_space(*this);
    }
    // 4. else the reduced set
    const ConZonotope reduced = reduce(int(G_.size(-2) / dim()) + 1);
    // 5. its zonotope
    return Zonotope(reduced.c(), reduced.generators());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
