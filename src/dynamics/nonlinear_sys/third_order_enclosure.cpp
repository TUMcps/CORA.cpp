// third_order_enclosure - boxes that contain the third derivatives of f over a box
//
// For every component i and triple of variables (j, k, l) of z = (x, u), a range that contains d3
// f_i / dz_j dz_k dz_l over the box, by interval arithmetic. The derivative is symmetric in j, k
// and l, so each set of three indices is derived once, on the first call. An entry that is
// identically 0 is skipped (none).
//
// The derivatives are taken and enclosed by the rules of the proven derivatives (priv_diff,
// priv_enclose), so an entry has its range only where f and its derivatives are defined on the
// whole box.
//
// Raises Error::dimension_mismatch if x or u is no column of the system's dimension, and
// Error::out_of_domain if the box leaves the domain of f;
// Error::reach_set_explosion where a third derivative overflows over it.
//
// Syntax:
//           T = sys.third_order_enclosure(x);
//           T = sys.third_order_enclosure(x, u);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and r components of f
//           x - the box of the states, bounds (n, 1)
//           u - the box of the inputs, bounds (m, 1); optional, none for a system without inputs
//
// Outputs:
//           T - r (n + m)^3 optional ranges, row-major over (i, j, k, l), each with bounds (1, 1)
//
// See also: hessian_enclosure

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp
// CORA.cpp: coracpp/nonlinearSys/third_order_enclosure
// CORALean: ContDynamics/NonlinearSys/Operations/DynExprThirdEncloseFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"
#include "dynamics/nonlinear_sys/private/priv_third_order.h" // IWYU pragma: keep

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The third derivatives T (i, j, k, l) of the components f by the d variables, by the rules of
/// the proven derivatives: f_i by z_j, z_k and z_l for j <= k <= l, at the six orders of
/// (j, k, l) one tree.
void aux_third_derivatives(std::vector<Expr> &T, const std::vector<Expr> &f, int64_t d) {
    const int64_t r = int64_t(f.size());
    T.assign(std::size_t(r * d * d * d), Expr(0.0));
    // the position of the entry i, (j, k, l)
    auto at = [d](int64_t i, const std::array<int64_t, 3> &p) {
        return std::size_t(((i * d + p[0]) * d + p[1]) * d + p[2]);
    };
    for (int64_t i = 0; i < r; ++i) {
        for (int64_t j = 0; j < d; ++j) {
            const Expr first = priv_diff(f[std::size_t(i)], int(j));
            for (int64_t k = j; k < d; ++k) {
                const Expr second = priv_diff(first, int(k));
                for (int64_t l = k; l < d; ++l) {
                    const Expr t = priv_diff(second, int(l));
                    for (const std::array<int64_t, 3> &p :
                         {std::array<int64_t, 3>{j, k, l}, std::array<int64_t, 3>{j, l, k},
                          std::array<int64_t, 3>{k, j, l}, std::array<int64_t, 3>{k, l, j},
                          std::array<int64_t, 3>{l, j, k}, std::array<int64_t, 3>{l, k, j}}) {
                        T[at(i, p)] = t;
                    }
                }
            }
        }
    }
}

/// The ranges of the entries of T that are not identically 0 over the variables z, by the proven
/// enclosure (DynExpr.encloseFloat); none for the others.
std::vector<std::optional<Range>> aux_enclose(const std::vector<Expr> &T,
                                              const std::vector<Range> &z) {
    std::vector<Expr> nonzero;
    for (const Expr &e : T) {
        if (!e.is_zero()) {
            nonzero.push_back(e);
        }
    }
    const std::vector<Range> ranges = priv_enclose(nonzero, z);
    priv_check_finite(ranges);
    std::vector<std::optional<Range>> out;
    out.reserve(T.size());
    std::size_t next = 0;
    for (const Expr &e : T) {
        out.push_back(e.is_zero() ? std::nullopt : std::optional<Range>(ranges[next++]));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// T(i, j, k, l) is symmetric in j, k and l: each set of three indices is derived once.
std::vector<std::optional<Range>>
NonlinearSys::third_order_enclosure(const Range &x, const std::optional<Range> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_point(x.lo, u ? std::optional<Tensor>(u->lo) : std::nullopt);
    }

    // 1. the box lies in the domain of f and of its derivatives
    priv_check_domain(*this, x, u);
    // 2. the number of variables: states and inputs
    const int64_t d = n_ + m_;
    // 3. the third derivatives, once
    std::call_once(third_->once, [&] { aux_third_derivatives(third_->T, f_, d); });
    // 4. the enclosure of the nonzero ones
    return aux_enclose(third_->T, priv_range_variables(x, u));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
