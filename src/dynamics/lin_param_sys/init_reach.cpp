// init_reach - the first step of reach of a linear parametric system
//
//           R_tp = (M1 + M2) R0 + RV
//           R_ti = enclose(R0, (M1 + M2) R0 + Rt) + F R0 + Cu - Rt + RV
//
// M1 + M2 is the series of e^{A dt} (M1 the matrix zonotope part with the center of the rest, M2
// the rest around its center), RV the input solution, Rt the part of the constant input and Cu its
// curvature; both sets are reduced to zonotope_order. The mappings (priv_mapping_matrix, priv_tie,
// priv_input_solution) are computed once and kept in the step for post. Raises
// Error::dimension_mismatch if R_init is not one zonotope of dimension n, or U or u_trans do not
// have the m columns of B; Error::wrong_value for an invalid option.
//
// Syntax:
//           LinParamStep R = sys.init_reach(R_init, U, u_trans, alg);
//
// Inputs:
//           sys - a linear parametric system
//           R_init - the initial set, a zonotope of dimension n
//           U - the input set without its center (reach removes it), a zonotope of dimension m
//           u_trans - the constant input (m)
//           alg - alg::LinParamStandard with time_step, taylor_terms, zonotope_order,
//             intermediate_terms and comp_time_point
//
// Outputs:
//           R.time_interval - the set over the first step
//           R.time_point - the set at the end of the step, if comp_time_point
//           R.mappings - the mappings of the step size, for post
//
// See also: post, reach

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/initReach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/algorithms/lin_param_reach.h"
#include "cora/dynamics/lin_param_sys/algorithms/lin_param_standard.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/lin_param_sys/private/priv.h"
#include "dynamics/lin_param_sys/private/priv_one_param.h"
#include "global/format.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinParamSys::init_reach are wrong.
void aux_check_inputs(const LinParamSys &self, const Zonotope &R_init,
                      const std::optional<Tensor> &B, const Zonotope &U, const Tensor &u_trans,
                      const alg::LinParamReach &alg) {
    validate_options(std::get<alg::LinParamStandard>(alg));
    // the initial set in the state space, the inputs of the columns of B
    if (!(R_init.center().expand_dims(-1).shape() == std::vector<int64_t>({self.dim(), 1}) &&
          R_init.generators().ndim() == 2)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "R_init must be one zonotope of the dimension " + std::to_string(self.dim()) +
                      ", got the center " + shape_text(R_init.center().expand_dims(-1).shape()));
    }
    const int64_t m = B ? self.input_dim() : U.dim();
    if (!(U.dim() == m && U.center().ndim() == 1 && u_trans.shape() == std::vector<int64_t>({m}))) {
        CORA_FAIL(Error::dimension_mismatch, "U and u_trans (m) need the " + std::to_string(m) +
                                                 " columns of B, got " + std::to_string(U.dim()) +
                                                 " and the shape " + shape_text(u_trans.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinParamStep LinParamSys::init_reach(const Zonotope &R_init, const Zonotope &U,
                                     const Tensor &u_trans, const alg::LinParamReach &alg) const {
    // check inputs
    InputChecks checks;

    if (checks.on()) {
        aux_check_inputs(*this, R_init, B_, U, u_trans, alg);
    }

    // 1. the algorithm of the standard form
    const auto &a = std::get<alg::LinParamStandard>(alg);
    // 2. one constant parameter: the steps that keep the entries of A dependent
    if (priv_one_param_applies(*this, a)) {
        return priv_one_param_first(*this, R_init, U, u_trans, a);
    }
    // 3. else the mappings of the step
    LinParamMappings mappings = priv_mappings(*this, U, u_trans, a);
    // 4. the curvature of the initial set
    const Zonotope curvature = mappings.correction * R_init;
    // 5. the first step
    return priv_first_step(R_init, curvature, std::move(mappings), a);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
