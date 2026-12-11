// priv_flow - the flow of a location over a time and the membership of a point in a region
//
// The flow of a location is that of its system (ContDynamics::flow) under the constant input and
// the offset c of the location: exact for a linear system, one Runge-Kutta-4 step of length tau for
// a nonlinear one. A region (an invariant or a guard) holds a point if every inequality holds up to
// tol relative to its bound, and every equality up to tol.
//
// Syntax:
//           Tensor x1 = priv_flow_step(loc, x, u, tau);
//           bool in = priv_region_contains(region, x, tol, "simulate");
//
// See also: hybrid_automaton/simulate.cpp

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the steps behind CORA's simulate of a location (ode45 there).

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/hybrid_dynamics/location/location.h"
#include "cora/hybrid_dynamics/region.h"
#include "hybrid_dynamics/hybrid_automaton/private/priv.h"

#include "cora/global/error.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the rows A p <= b (an equality: A p = b) hold at the point p, up to the relative
/// tolerance tol; no rows hold trivially.
bool aux_rows_hold(const Tensor &A, const Tensor &b, const std::vector<double> &p, double tol,
                   bool equality) {
    if (!A.defined() || A.ndim() != 2 || A.shape()[0] == 0) {
        return true;
    }
    const std::vector<double> a = A.data(), c = b.data();
    const int64_t rows = A.shape()[0], n = A.shape()[1];
    for (int64_t r = 0; r < rows; ++r) {
        double v = -c[std::size_t(r)];
        for (int64_t j = 0; j < n; ++j) {
            v += a[std::size_t(r * n + j)] * p[std::size_t(j)];
        }
        const double bound = tol * std::max(1.0, std::abs(c[std::size_t(r)]));
        if (v > bound || (equality && v < -bound)) {
            return false;
        }
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The state after the time tau from x with the constant input u: the exact step of a linear flow,
/// one Runge-Kutta step of a nonlinear one.
Tensor priv_flow_step(const Location &loc, const Tensor &x, const std::optional<Tensor> &u,
                      double tau) {
    // 1. the flow of the system of the location, with the offset of the location
    return loc.system().flow(x, u, tau, loc.c());
}


// The Regions -------------------------------------------------------------------------------------

/// Whether the point x lies in the invariant or guard R, up to the relative tolerance tol; a level
/// set region is refused with Error::not_supported, naming `op`.
bool priv_region_contains(const Region &R, const Tensor &x, double tol, const char *op) {
    // 1. refused for a level set region
    if (region_level_set(R)) {
        CORA_FAIL(Error::not_supported,
                  std::string(op) + ": a level set invariant or guard is not supported");
    }
    // 2. the inequalities and the equalities of the polytope
    const Polytope::Constraints C = std::get<Polytope>(R).constraints();
    // 3. the point on the host
    const std::vector<double> p = x.data();
    // 4. every inequality holds and every equality
    return aux_rows_hold(C.A, C.b, p, tol, false) && aux_rows_hold(C.Ae, C.be, p, tol, true);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
