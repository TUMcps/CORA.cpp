// fun_han - the values of the constraints at points or over an interval
//
//           y_i = f_i(x),  i = 1..m
//
// For points the values are exact evaluations of the expressions; for an interval they are the
// interval evaluation of each f_i over it, so each value is an enclosure of the range. Raises
// Error::dimension_mismatch if the points are not (..., n) or the interval is not a single interval
// of dimension n.
//
// Syntax:
//           y = L.fun_han(x);
//           J = L.fun_han(I);
//
// Inputs:
//           L - a level set of dimension n with m constraints
//           x - points (..., n)
//           I - a single interval of dimension n
//
// Outputs:
//           y - the values of the m constraints at each point (..., m)
//           J - an interval of dimension m that holds the values of the constraints over I
//
// See also: contains, is_intersecting

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of LevelSet, split from level_set.cpp
// CORA.cpp: coracpp/levelSet/functions

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "global/format.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>


using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LevelSet::fun_han are wrong.
void aux_check_inputs(const LevelSet &self, const Tensor &x) {
    if (!(is_vector(x, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the points must be (..., " + std::to_string(self.dim()) +
                      "), one per row, got the shape " + shape_text(x.shape()));
    }
}

/// Raises if the inputs of LevelSet::fun_han are wrong.
void aux_check_inputs(const LevelSet &self, const Interval &I) {
    // the bounds of the interval as the ranges of the states
    if (!(I.elem_rank() == 1 && I.inf().shape() == std::vector<int64_t>({self.dim()}))) {
        CORA_FAIL(Error::dimension_mismatch, "the interval must be a single interval of " +
                                                 std::to_string(self.dim()) + " states");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor LevelSet::fun_han(const Tensor &x) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, x);
    }

    // 1. one tensor per state, all of one shape, then one entry per constraint
    std::vector<Tensor> state;
    // 2. room for the states
    state.reserve(std::size_t(dim()));
    // 3. one per state
    for (int64_t j = 0; j < dim(); ++j) {
        state.push_back(x.slice(-1, j, j + 1));
    }
    // 4. the values
    return Tensor::concat(Expr::eval_tensor(eq_, state), -1);
}

Interval LevelSet::fun_han(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I);
    }

    // 1. each state a range (1, 1), as the expressions take them
    const Tensor inf = I.inf().expand_dims(-1), sup = I.sup().expand_dims(-1);
    // 2. the states
    std::vector<Range> state;
    // 3. room
    state.reserve(std::size_t(dim()));
    // 4. one range per state
    for (int64_t j = 0; j < dim(); ++j) {
        state.emplace_back(inf.slice(0, j, j + 1), sup.slice(0, j, j + 1));
    }
    // 5. the bounds
    std::vector<Tensor> lo, hi;
    // 6. room
    lo.reserve(eq_.size());
    hi.reserve(eq_.size());
    // 7. one per constraint
    for (const Range &r : Expr::enclose(eq_, state)) {
        lo.push_back(r.lo);
        hi.push_back(r.hi);
    }
    // 8. the interval
    return {Tensor::concat(lo, 0).squeeze(-1), Tensor::concat(hi, 0).squeeze(-1)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
