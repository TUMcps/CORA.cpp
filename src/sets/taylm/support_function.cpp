// support_function - the bound of Taylor models in a direction
//
// The models scaled by the entries of the direction are added (times, sum) and the bounds of the
// sum taken (bounds). 'upper' is its upper end; 'lower' is minus the upper end in the direction
// -dir.
//
// Syntax:
//           double val = Taylm::support_function(T, dir);
//           double val = Taylm::support_function(T, dir, type);
//
// Inputs:
//           T - the models of the n coordinates
//           dir - the direction (n)
//           type - which bound (optional):
//             "upper" (default)   an upper bound of dir . x over the set
//             "lower"             a lower bound
//
// Outputs:
//           val - the bound
//
// See also: interval

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/taylm/taylm.h"

#include <cstddef>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The upper end of the bounds of the sum of d_i T_i.
double aux_upper(const std::vector<Taylm> &T, const std::vector<double> &d) {
    std::vector<Taylm> scaled;
    scaled.reserve(T.size());
    for (std::size_t i = 0; i < T.size(); ++i) {
        scaled.push_back(T[i].times(d[i]));
    }
    return Taylm::sum(scaled).bounds()[1];
}

/// The lower bound: minus the upper bound in the opposite direction.
double aux_lower(const std::vector<Taylm> &T, std::vector<double> d) {
    for (double &x : d) {
        x = -x;
    }
    return -aux_upper(T, d);
}

/// Raises if the inputs of Taylm::support_function are wrong.
void aux_check_inputs(const std::vector<Taylm> &T, const Tensor &dir, const std::string &type) {
    if (T.empty() || dir.ndim() != 1 || std::size_t(dir.shape()[0]) != T.size()) {
        CORA_FAIL(Error::dimension_mismatch, "the direction needs one entry per model");
    }
    if (type != "upper" && type != "lower") {
        CORA_FAIL(Error::wrong_value, "the type is 'upper' or 'lower', not '" + type + "'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

double Taylm::support_function(const std::vector<Taylm> &T, const Tensor &dir,
                               const std::string &type) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(T, dir, type);
    }

    // 1. the entries of the direction
    const std::vector<double> d = dir.data();
    // 2. the bound
    return type == "upper" ? aux_upper(T, d) : aux_lower(T, d);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
