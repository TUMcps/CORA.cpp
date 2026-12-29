// interval - the interval hull of a constrained zonotope
//
// Without constraints it is the interval enclosure of the zonotope. With constraints the range of
// every coordinate is found by two linear programs (the empty interval for an empty set). Not a
// batch if there are constraints.
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           I = cz.interval();
//
// Inputs:
//           cz - constrained zonotope of dimension n
//
// Outputs:
//           I - the smallest interval that contains the set
//
// Guarantee: outer
//
// See also: center, Zonotope::interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@conZonotope/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/interval/interval.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_check_data.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The range of every coordinate by a linear program per end; empty if the set has no point.
Interval aux_box(const Tensor &c, const HostConZonotope &H) {
    std::vector<double> inf(std::size_t(H.n)), sup(std::size_t(H.n));
    for (int64_t i = 0; i < H.n; ++i) {
        std::vector<double> direction(std::size_t(H.n), 0.0);
        direction[i] = 1.0;
        const auto range = priv_range(H, direction);
        if (!range) {
            return Interval::empty(H.n);
        }
        inf[i] = range->first;
        sup[i] = range->second;
    }
    return {Tensor::like(c, inf, {H.n}), Tensor::like(c, sup, {H.n})};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval ConZonotope::interval_impl() const {
    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    priv_check_range({c_, G_, A(), b()});
    // 2. no constraint: the interval enclosure of the zonotope
    if (A().shape()[A().ndim() - 2] == 0) {
        return Zonotope(c_, G_).interval();
    }
    // 3. CORA drops the zero generators first; the ranges do not change
    const HostConZonotope H = priv_host_con_zonotope(priv_compact(*this));
    // 4. the range of every coordinate
    return aux_box(c_, H);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
