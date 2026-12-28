// priv - the parameters as inputs, the parameters of a step, and their check
//
// Syntax:
//           InputVectorField h = priv_joint(f, m);
//           Interval Pk = priv_parameters_of_step(P, k);
//           priv_check_parameter_set(P, q, per_step);
//           priv_check_step(sys, R, U, P, alg);
//
// Inputs:
//           f - the dynamics f(x, u, p)
//           m - the number of inputs u
//           P - the parameters, one interval (q) or one per step (K, q)
//           k - the number of the step
//           q - the number of parameters
//           per_step - whether one interval per step is allowed
//           sys - the system
//           R - the set at the start of a step
//           U - the input set
//           alg - the options of the step
//
// Outputs:
//           h - the field f(x, (u, p))
//           Pk - the parameters of step k, the last ones after the last row
//
// See also: priv_param_step

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA keeps the parameters apart in the generated files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/nonlin_param_sys/private/priv.h"
#include "cora/dynamics/nonlin_param_sys/algorithms/param_linearization.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/options.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora::sets;
using namespace cora::tensor;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

InputVectorField priv_joint(const ParamVectorField &f, int64_t m) {
    // 1. the first m entries are the inputs, the others the parameters
    return [f, m](const std::vector<Expr> &x, const std::vector<Expr> &v) {
        const auto split = v.begin() + m;
        return f(x, std::vector<Expr>(v.begin(), split), std::vector<Expr>(split, v.end()));
    };
}

Interval priv_parameters_of_step(const Interval &P, int64_t k) {
    // 1. one interval for all steps
    if (P.inf().ndim() == 1) {
        return P;
    }
    // 2. the row of the step
    const int64_t row = std::min(k, P.inf().size(0) - 1);
    return {P.inf().slice(0, row, row + 1).squeeze(0), P.sup().slice(0, row, row + 1).squeeze(0)};
}

void priv_check_step(const NonlinParamSys &sys, const Zonotope &R, const std::optional<Zonotope> &U,
                     const Interval &P, const alg::ParamLinearization &alg) {
    // 1. the options and the parameters
    validate_options(alg);
    priv_check_parameter_set(P, sys.param_dim(), false);
    // 2. the dimensions of the sets
    if (!(R.dim() == sys.dim() && (!U || U->dim() == sys.input_dim()))) {
        CORA_FAIL(Error::dimension_mismatch, "the sets must be of the " +
                                                 std::to_string(sys.dim()) + " states and the " +
                                                 std::to_string(sys.input_dim()) + " inputs");
    }
}

void priv_check_parameter_set(const std::optional<Interval> &P, int64_t q, bool per_step) {
    // 1. there is one, bounded
    if (!P || !P->is_bounded().all() || P->is_empty()) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the problem needs a bounded, nonempty parameter_set"));
    }
    // 2. of the q parameters
    if (P->inf().size(-1) != q || P->inf().ndim() > 2) {
        CORA_FAIL(Error::dimension_mismatch, "the parameter_set must be an interval of the " +
                                                 std::to_string(q) + " parameters");
    }
    // 3. one per step only where the algorithm reads it
    if (P->inf().ndim() == 2 && !per_step) {
        CORA_FAIL(
            Error::not_supported,
            std::string("one parameter_set per step needs the algorithm param_linearization"));
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
