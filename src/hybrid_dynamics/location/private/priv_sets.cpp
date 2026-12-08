// priv_sets - the set helpers of the location's private functions
//
// A reachable set of a location is a zonotope or a zonotope bundle; these take it apart, put it
// together, test it against a polytope (an approximate test with the tolerance 1e-8), and give
// the bases of a guard hyperplane.
//
// Syntax:
//           std::vector<Zonotope> parts = priv_zonotopes(S);
//           Set S = priv_bundle(parts);
//
// See also: priv.h

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA.cpp only: CORA's sets carry these operations themselves (zonoBundle.Z, isIntersecting_).

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/level_set/level_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/hybrid_dynamics/location/location.h"
#include "cora/hybrid_dynamics/region.h"
#include "global/gram_schmidt.h"
#include "hybrid_dynamics/location/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <variant>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

std::vector<Zonotope> priv_zonotopes(const Set &S) {
    if (S.is<Zonotope>()) {
        return {S.as<Zonotope>()};
    }
    // CORA's guard code works on zonotope(R) of a polynomial zonotope
    if (S.is<PolyZonotope>()) {
        return {S.as<PolyZonotope>().zonotope()};
    }
    return S.as<ZonoBundle>().zonotopes();
}

Set priv_bundle(std::vector<Zonotope> parts) {
    if (parts.size() == 1) {
        return std::move(parts.front());
    }
    return ZonoBundle(std::move(parts));
}

bool priv_meets(const Polytope &P, const Set &S) {
    // CORA's isIntersecting_(P, S, 'approx', 1e-8) for the two classes a location holds
    if (S.is<Zonotope>()) {
        return P.is_intersecting(S.as<Zonotope>(), "approx", numerics::kGuardMeet);
    }
    if (S.is<PolyZonotope>()) {
        return S.as<PolyZonotope>().is_intersecting(P, numerics::kGuardMeet);
    }
    return P.is_intersecting(S.as<ZonoBundle>(), "approx", numerics::kGuardMeet);
}


// The regions ----------------------------------------------------------------------------------

bool priv_meets(const Region &R, const Set &S) {
    if (const auto *P = std::get_if<Polytope>(&R)) {
        return priv_meets(*P, S);
    }
    return std::get<LevelSet>(R).is_intersecting(*S, numerics::kGuardMeet);
}

bool priv_region_empty(const Region &R) {
    if (const auto *P = std::get_if<Polytope>(&R)) {
        return P->representsa("emptySet");
    }
    // a constraint with no solution anywhere leaves nothing (an unevaluable range proves nothing)
    const LevelSet &L = std::get<LevelSet>(R);
    try {
        const Interval F = L.fun_han(Interval::unbounded(L.dim()));
        const std::vector<double> lo = F.inf().data(), hi = F.sup().data();
        // one constraint that no point can satisfy is enough
        for (std::size_t i = 0; i < lo.size(); ++i) {
            const CompOp op = L.comp_ops()[i];
            if (op == CompOp::le && lo[i] > 0) {
                return true;
            }
            if (op == CompOp::lt && lo[i] >= 0) {
                return true;
            }
            if (op == CompOp::eq && (lo[i] > 0 || hi[i] < 0)) {
                return true;
            }
        }
    } catch (const Error &) {
        return false;
    }
    return false;
}


// The point test ----------------------------------------------------------------------------------

bool priv_region_contains(const Region &R, const Tensor &c) {
    if (const auto *P = std::get_if<Polytope>(&R)) {
        return P->contains(c, "exact", numerics::kGuardSide).all();
    }
    return std::get<LevelSet>(R).contains(c, numerics::kGuardSide).all();
}

Tensor priv_basis_of(const Tensor &a) {
    const std::vector<std::vector<double>> Q = gram_schmidt(a.data());
    const std::size_t n = Q.size();
    // the vectors are the columns
    std::vector<double> B(n * n);
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            B[i * n + j] = Q[j][i];
        }
    }
    return Tensor::like(a, B, {int64_t(n), int64_t(n)});
}

std::pair<Tensor, double> priv_hyperplane(const Polytope &guard) {
    // CORA's normalizeConstraints(guard, 'A'): the equality as a unit normal and its offset
    const Tensor a = guard.Ae().slice(-2, 0, 1).matrix_transpose();
    const double norm = std::sqrt(a.square().sum().item());
    return {a / norm, guard.be().data()[0] / norm};
}

const Tensor &priv_flow_matrix(const Location &loc, const char *what) {
    if (const auto *sys = std::get_if<LinearSys>(&loc.flow())) {
        return sys->A();
    }
    CORA_FAIL(Error::not_supported,
              std::string(what) + ": the flow of a LinParamSys cannot be evaluated during reach, "
                                  "nor a nonlinear flow as a matrix");
}

// A nonlinear flow evaluates f; a linear one is A x plus the center of its input.
Tensor priv_flow_at(const Location &loc, const Tensor &x, const Zonotope &U_state,
                    const char *what) {
    if (const auto *sys = std::get_if<NonlinearSys>(&loc.flow())) {
        return sys->input_dim() == 0 ? sys->dynamics(x) : sys->dynamics(x, U_state.center());
    }
    return priv_flow_matrix(loc, what).matmul(x.expand_dims(-1)).squeeze(-1) + U_state.center();
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
