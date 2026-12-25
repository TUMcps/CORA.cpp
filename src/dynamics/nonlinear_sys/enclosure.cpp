// enclosure - a box that contains f over a box of states and inputs
//
// Evaluates every component of f in interval arithmetic over the box, so the result contains f(x,
// u) for all x and u in the box.
//
// Raises Error::dimension_mismatch if x or u is no column of the system's dimension, and
// Error::reach_set_explosion where f overflows over the box: a range with a NaN or infinite end.
//
// Syntax:
//           F = sys.enclosure(x);
//           F = sys.enclosure(x, u);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and r components of f
//           x - the box of the states, bounds (n, 1)
//           u - the box of the inputs, bounds (m, 1); optional, none for a system without inputs
//
// Outputs:
//           F - the range of f, bounds (r, 1)
//
// See also: hessian_enclosure, third_order_enclosure

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp
// CORA.cpp: coracpp/nonlinearSys/enclosure
// CORALean: ContDynamics/NonlinearSys/Operations/DynExprEncloseFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"

#include <optional>
#include <vector>


using namespace cora::tensor;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// One range per component, joined into a column.
Range NonlinearSys::enclosure(const Range &x, const std::optional<Range> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_point(x.lo, u ? std::optional<Tensor>(u->lo) : std::nullopt);
    }

    // 1. the enclosure of each component, which must be finite
    const std::vector<Range> F = Expr::enclose(f_, variables(x, u));
    priv_check_finite(F);
    // 2. their lower and upper bounds
    std::vector<Tensor> lo, hi;
    // 3. of each component
    for (const Range &r : F) {
        lo.push_back(r.lo);
        hi.push_back(r.hi);
    }
    // 4. the bounds of all components
    return {Tensor::concat(lo, -2), Tensor::concat(hi, -2)};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
