// validate_vectors - the validate_vectors of NonlinearSys
//
// Syntax:
//           N.validate_vectors(op, x, u);
//
// Inputs:
//           op - a char
//           x - a Tensor
//           u - a std::optional<Tensor>
//
// Outputs:
//           -
//
// See also: nonlinear_sys

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   10-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys/private/priv_third_order.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "global/format.h"

#include <algorithm>
#include <array>
#include <mutex>

namespace cora {


// ===========================================  MAIN  =========================================== //

void NonlinearSys::validate_vectors(const char *op, const Tensor &x,
                                    const std::optional<Tensor> &u) const {
    detail::Validation checks; // ---
    // the point and the input are vectors
    CORA_CHECK(x.defined() && x.shape() == std::vector<int64_t>({n_}), Error::dimension_mismatch,
               [&] {
                   return std::string(op) + ": the point must be a vector (" + std::to_string(n_) +
                          "), got the shape " + (x.defined() ? shape_text(x.shape()) : "none");
               });
    // the input is needed exactly when the system has inputs
    CORA_CHECK(m_ == 0 || (u && u->defined() && u->shape() == std::vector<int64_t>({m_})),
               Error::dimension_mismatch, [&] {
                   return std::string(op) + ": the input must be a vector (" + std::to_string(m_) +
                          ")";
               });
    // end of input checks ---
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
