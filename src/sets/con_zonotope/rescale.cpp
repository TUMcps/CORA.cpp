// rescale - the same constrained zonotope with every factor scaled to the range it takes
//
// The result has the center c + G m, the generators G diag(r) and the constraints A diag(r) x = b -
// A m for the middle m and the radius r of the ranges of the factors. Method "exact" finds the
// range of each factor by two linear programs; "iter" is the CORALean
// ConZonotope.rescaleIterFloat: one pass of interval arithmetic over combinations of the
// constraints (private/priv_rescale_iter.cpp). The generators and the constraints keep their order.
// Ranges that overflow leave the set as it is. A set without constraints is Error::special_error
// and an empty one Error::empty_set ("iter": one whose pass certifies an empty range). Not a batch.
//
// Syntax:
//           cZres = cz.rescale();
//           cZres = cz.rescale(method);
//
// Inputs:
//           cz - constrained zonotope with constraints
//           method - how the ranges are found (optional):
//             "exact" (default)   two linear programs per factor
//             "iter"              interval arithmetic on combined constraints
//
// Outputs:
//           cZres - the same set whose factors in [-1, 1] take every value of the range
//
// Guarantee: exact
//
// See also: quad_map, compact
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@conZonotope/rescale.m
// CORA: contSet/@conZonotope/private/priv_ksi_optimizer.m
// CORALean: ContSet/ConZonotope/Float/Operations/RescaleIter.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/con_zonotope/private/priv_rescale_iter.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The set on which the rescaling runs: the generators as columns, the constraints, and the ranges
/// of the factors.
struct Rescaling {
    Tensor G;
    Polytope F;
    std::vector<double> lo, hi;
};

/// The host form of the set; fails if it is empty.
HostConZonotope aux_nonempty_host(const ConZonotope &self) {
    HostConZonotope H = priv_host_con_zonotope(self);
    if (priv_is_empty(H)) {
        CORA_FAIL(Error::empty_set, std::string("the constrained zonotope is empty"));
    }
    return H;
}

/// The exact ranges of the factors, by a linear program per bound.
Rescaling aux_exact_ranges(const ConZonotope &self, const HostConZonotope &H) {
    Rescaling s{self.generators().matrix_transpose(), self.factor_polytope(), {}, {}};
    std::tie(s.lo, s.hi) = priv_factor_ranges(H);
    return s;
}

/// The ranges by CORALean pass of interval arithmetic over combinations of the constraints.
Rescaling aux_iterated_ranges(const ConZonotope &self) {
    const std::vector<double> A = self.A().data(), b = self.b().data();
    const int64_t m = self.generators().shape()[0];
    std::optional<FactorRanges> r = priv_rescale_iter(A, b, m, machine_eps(self.c().dtype()));
    if (!r) {
        CORA_FAIL(Error::empty_set, std::string("the constrained zonotope is empty"));
    }
    return {self.generators().matrix_transpose(), self.factor_polytope(), std::move(r->lo),
            std::move(r->hi)};
}

/// Whether every bound of the ranges is finite.
bool aux_finite(const Rescaling &s) {
    const auto finite = [](double x) { return std::isfinite(x); };
    return std::all_of(s.lo.begin(), s.lo.end(), finite) &&
           std::all_of(s.hi.begin(), s.hi.end(), finite);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::rescale are wrong.
void aux_check_inputs(const std::string &method, const ConZonotope &self) {
    if (!(method == "exact" || method == "iter")) {
        CORA_FAIL(Error::wrong_value, "the method must be 'exact' or 'iter', got '" + method + "'");
    }
    if (!(self.c().ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("a linear program per factor; it supports a single set, not a "
                              "batch"));
    }
    if (!(self.A().numel() != 0)) {
        CORA_FAIL(Error::special_error, std::string("no constraints left!"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope ConZonotope::rescale(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, *this);
    }

    // 1. the ranges of the factors: "exact" by linear programs, "iter" by CORALean pass
    const Rescaling s = method == "exact" ? aux_exact_ranges(*this, aux_nonempty_host(*this))
                                          : aux_iterated_ranges(*this);
    // 2. ranges that overflowed bound nothing: the set stays
    if (!aux_finite(s)) {
        return *this;
    }
    // 3. the ranges as an interval
    const Interval ranges(Tensor::like(c_, s.lo, {int64_t(s.lo.size())}),
                          Tensor::like(c_, s.hi, {int64_t(s.lo.size())}));
    // 4. its middle
    const Tensor middle = ranges.center();
    // 5. its radius reaches both ends, as in Interval::zonotope
    const Tensor radius = (ranges.sup() - middle).maximum(middle - ranges.inf());
    // 6. the factors x = middle + diag(radius) y in the generators and in the rows
    ConZonotope scaled((c_.expand_dims(-1) + s.G.matmul(middle.expand_dims(-1))).squeeze(-1),
                       s.G.multiply(radius.expand_dims(0)).matrix_transpose(),
                       s.F.rescale_cols(middle, radius));
    return with_shape_of(std::move(scaled), *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
