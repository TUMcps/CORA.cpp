// interval - the constructors of an interval, checked
//
//           I = {x | inf <= x <= sup}
//
// Batch first, as PyTorch (#163): an interval has the bounds (batch..., n), an interval matrix
// (Interval::matrix) the bounds (batch..., r, c). Its products, square and norms are methods here,
// its exponential is in linear_sys/mat_exp. In a matrix operation an interval is the column (n, 1).
// Points are (..., n), scalar results (batch...). An empty member is flagged in empty_mask(), its
// bounds keep n. Immutable: every operation returns a new interval.
//
// Syntax:
//           Interval I(inf, sup);
//           Interval A = Interval::matrix(inf, sup);
//           Interval A = Interval::from_center_delta(center, delta);
//           Interval I = Interval::empty(n);
//           Interval I = Interval::origin(n);
//           Interval I = Interval::unbounded(n);
//           Interval I = Interval::enclose_points(points);
//           Interval I = S.interval();
//
// Inputs:
//           inf - lower bounds (batch..., n) of an interval, (batch..., r, c) of an interval matrix
//           sup - upper bounds (batch..., n) or (batch..., r, c), of the shape of inf, with inf <=
//             sup
//           center - center of an interval matrix (batch..., r, c)
//           delta - radius of an interval matrix up to its sign (batch..., r, c), of the shape of
//             center
//           n - the dimension: n >= 0 for empty and unbounded, n >= 1 for origin
//           points - points, one per row (batch..., N, n), N >= 1
//           S - a set of dimension n, of any class
//
// Outputs:
//           I - the interval with the bounds inf and sup; the empty interval of dimension n; the
//             interval {0}; the interval (-Inf, Inf)^n; the tightest interval enclosure of the
//             points; the tightest interval enclosure of S
//           A - the interval matrix with the bounds inf and sup; the one with the bounds center -
//             |delta| and center + |delta|
//
// See also: generate_random, Zonotope::Zonotope

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@interval/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_flat.h"

#include <cstdlib>
#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether inf <= sup everywhere (NaN bounds are left to the caller).
bool aux_ordered(const Tensor &inf, const Tensor &sup) {
    for (const double width : (sup - inf).data()) {
        if (width < 0) {
            return false;
        }
    }
    return true;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::Interval are wrong.
void aux_check_inputs(const Tensor &inf_, const Tensor &sup_, int elem_rank_) {
    // tensors of one shape with the element axes
    if (!(inf_.defined() && sup_.defined())) {
        CORA_FAIL(Error::wrong_input_in_constructor, std::string("the bounds must be tensors"));
    }
    if (!(inf_.ndim() >= elem_rank_ && inf_.shape() == sup_.shape())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("the bounds must be ") +
                      (elem_rank_ == 1 ? "vectors (..., n)" : "matrices (..., r, c)") +
                      " of one shape, got " + shape_text(inf_.shape()) + " and " +
                      shape_text(sup_.shape()));
    }
    // the bounds must be ordered
    if (!(aux_ordered(inf_, sup_))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("the lower bound exceeds the upper one somewhere; give inf <= sup"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval::Interval(Tensor inf, Tensor sup) : Interval(std::move(inf), std::move(sup), 1, {}) {}

Interval Interval::matrix(Tensor inf, Tensor sup) {
    // 1. the matrix
    return {std::move(inf), std::move(sup), 2, {}};
}

Interval Interval::tensor(const Tensor &inf, const Tensor &sup, const Shape &shape) {
    // 1. matrices have an algebra of their own
    if (shape.size() == 2) {
        return matrix(inf, sup);
    }
    // 2. the vectors of the entries, which remember the shape
    return with_tensor_shape(Interval(priv_flat(inf, shape), priv_flat(sup, shape)), shape);
}

Interval::Interval(Tensor inf, Tensor sup, int elem_rank, EmptyMask empty)
    : ContSet(kClassId, std::move(empty)), inf_(std::move(inf)), sup_(std::move(sup)),
      elem_rank_(elem_rank) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(inf_, sup_, elem_rank_);
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
