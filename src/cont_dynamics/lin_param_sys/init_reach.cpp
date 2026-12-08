// init_reach - the first step of reach of a linear parametric system, as CORA's initReach
//
// The mappings of the step size are computed (priv_mapping_matrix, priv_tie,
// priv_input_solution) and kept in the step for post. The set over the step encloses R_init and
// M1 R_init + M2 R_init + Rtrans, with the curvature F R_init and the input; the set at the end
// is the image plus the input.
//
// Syntax:
//           LinParamStep R = sys.init_reach(R_init, U, u_trans, alg);
//
// Inputs:
//           R_init - the initial set (n)
//           U - the input set (m) without its center (reach removes it)
//           u_trans - the constant input (m)
//           alg - alg::LinParamStandard
//
// Outputs:
//           R - the sets of the first step and the mappings
//
// See also: post, reach

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/initReach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/lin_param_sys/private/priv.h"
#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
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
    std::get<alg::LinParamStandard>(alg).validate();
    // the initial set in the state space, the inputs of the columns of B
    if (!(R_init.center().expand_dims(-1).shape() == std::vector<int64_t>({self.dim(), 1}) &&
          R_init.generators().ndim() == 2)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "init_reach: R_init must be one zonotope of the dimension " +
                      std::to_string(self.dim()) + ", got the center " +
                      shape_text(R_init.center().expand_dims(-1).shape()));
    }
    const int64_t m = B ? self.input_dim() : U.dim();
    if (!(U.dim() == m && U.center().ndim() == 1 && u_trans.shape() == std::vector<int64_t>({m}))) {
        CORA_FAIL(Error::dimension_mismatch, "init_reach: U and u_trans (m) need the " +
                                                 std::to_string(m) + " columns of B, got " +
                                                 std::to_string(U.dim()) + " and the shape " +
                                                 shape_text(u_trans.shape()));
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
    // 2. the mappings of the step
    LinParamMappings mappings = priv_mappings(*this, U, u_trans, a);
    // 3. the curvature of the initial set
    const Zonotope curvature = mappings.correction * R_init;
    // 4. the first step
    return priv_first_step(R_init, curvature, std::move(mappings), a);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
