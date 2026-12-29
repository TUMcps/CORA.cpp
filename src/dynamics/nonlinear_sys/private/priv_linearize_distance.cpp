// priv_linearize_distance - see priv_linearize_distance.h
//
// Syntax:
//           std::optional<double> d = priv_linearize_distance(sys, x, u, f0, J);
//
// Inputs:
//           sys - a nonlinear system with n states and m inputs
//           x - the expansion point of the states (n)
//           u - the expansion point of the inputs (m), none for a system without inputs
//           f0 - the computed value (n)
//           J - the computed Jacobians by the states and by the inputs
//
// Outputs:
//           d - the bound, infinite without finite enclosures, empty for a field that has none

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA takes the computed value and Jacobians as they are
// CORALean: ContDynamics/NonlinearSys/Operations/LinearizeDistanceFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/nonlinear_sys/private/priv_linearize_distance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/nonlinear_sys/private/priv_directed_enclosure.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"
#include "global/directed_rounding.h"
#include "global/scalar_interval.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The farthest value from its enclosure, rounded up; infinite if a bound is not finite.
double aux_farthest(const std::vector<double> &values,
                    const std::vector<cora::detail::ScalarInterval> &ranges) {
    double d = 0;
    for (std::size_t k = 0; k < ranges.size(); ++k) {
        const double below = cora::detail::sub_up(values[k], ranges[k].lo);
        const double above = cora::detail::sub_up(ranges[k].hi, values[k]);
        if (!std::isfinite(below) || !std::isfinite(above)) {
            return std::numeric_limits<double>::infinity();
        }
        d = std::max({d, below, above});
    }
    return d;
}

/// The Jacobians row by row over all variables, as the trees of the model.
std::vector<double> aux_rows(const Jacobians &J, int64_t m) {
    return (m > 0 ? Tensor::concat({J.x, J.u}, -1) : J.x).data();
}

/// The point (x, u) as the variables of the trees.
std::vector<double> aux_point(const Tensor &x, const std::optional<Tensor> &u) {
    std::vector<double> z = x.data();
    if (u) {
        const std::vector<double> inputs = u->data();
        z.insert(z.end(), inputs.begin(), inputs.end());
    }
    return z;
}

/// The largest magnitude of the value and the Jacobians.
double aux_size(const Tensor &f0, const Jacobians &J, int64_t m) {
    const double size = std::max(f0.abs().max().item(), J.x.abs().max().item());
    return m > 0 ? std::max(size, J.u.abs().max().item()) : size;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<double> priv_linearize_distance(const NonlinearSys &sys, const Tensor &x,
                                              const std::optional<Tensor> &u, const Tensor &f0,
                                              const Jacobians &J) {
    // 1. the point (x, u) as the variables of the trees
    const std::vector<double> z = aux_point(x, u);
    // 2. the enclosures of the value and of the Jacobians
    const auto F = priv_directed_enclosure(sys.expressions(), z);
    const auto D = priv_directed_enclosure(priv_model(sys).jacobian, z);
    // 3. none for a field without them
    if (!F || !D) {
        return std::nullopt;
    }
    // 4. the farthest entry
    return std::max(aux_farthest(f0.data(), *F), aux_farthest(aux_rows(J, sys.input_dim()), *D));
}

void priv_check_linearized(const NonlinearSys &sys, const Linearized &lin) {
    // 1. only while answers are checked: there a certificate holds
    if (!linprog_checked()) {
        return;
    }
    // 2. the Jacobians that linearize computed at the point
    const std::optional<Tensor> u =
        sys.input_dim() > 0 ? std::optional<Tensor>(lin.u_star) : std::nullopt;
    const Jacobians J = sys.jacobian(lin.x_star, u);
    // 3. the proven distance, of rounding size
    const std::optional<double> d = priv_linearize_distance(sys, lin.x_star, u, lin.f0, J);
    const double size = aux_size(lin.f0, J, sys.input_dim());
    // 4. refused if it is too large
    if (d && !(*d <= 8 * std::sqrt(machine_eps(lin.f0.dtype())) * (1 + size))) {
        CORA_FAIL(Error::not_supported,
                  "the computed value and Jacobians are not proven within rounding "
                  "errors of the exact ones (distance " +
                      std::to_string(*d) + ")");
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
