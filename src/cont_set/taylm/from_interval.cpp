// from_interval - the from_interval of Taylm
//
// Syntax:
//           res = Taylm::from_interval(I);
//           res = Taylm::from_interval(I, max_order);
//
// Inputs:
//           I - an Interval
//           max_order - a int
//
// Outputs:
//           res - a std::vector<Taylm>
//
// See also: taylm

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Taylm, split from taylm.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/taylm/private/priv_check_order.h"
#include "cont_set/taylm/private/priv_unit.h"
#include "cora/cont_set/taylm/taylm.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Taylm::from_interval are wrong.
void aux_check_inputs(const Interval &I) {
    if (!(I.is_bounded().all() && !I.is_empty() && I.elem_rank() == 1 && I.inf().ndim() == 1))
        CORA_FAIL(Error::wrong_value,
                  std::string("Taylm::from_interval: the box must be one bounded box"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Taylm> Taylm::from_interval(const Interval &I, int max_order) {
    // check inputs
    InputChecks checks;

    priv_check_order(max_order, "Taylm::from_interval");

    if (checks.on()) aux_check_inputs(I);

    // one variable per coordinate of the box
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    const auto n = int64_t(lo.size());
    std::vector<Taylm> out;
    for (int64_t i = 0; i < n; ++i) {
        Taylm t(n, max_order);
        // x_i = mid + rad a_i, with the constant and the linear term
        const double mid = 0.5 * (lo[std::size_t(i)] + hi[std::size_t(i)]);
        const double rad = 0.5 * (hi[std::size_t(i)] - lo[std::size_t(i)]);
        if (mid != 0.0) t.terms_[Monomial(std::size_t(n), 0)] = mid;
        if (rad != 0.0) t.terms_[priv_unit(n, i)] = rad;
        out.push_back(std::move(t));
    }
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
