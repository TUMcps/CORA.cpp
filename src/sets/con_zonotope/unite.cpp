// unite - a constrained zonotope that contains the union of constrained zonotopes
//
// The sets with constraints are rescaled and their zonotopes enclosed pairwise (the iterative
// union). The generators of that enclosure, of unit length, are scaled and its center moved, by a
// linear program, to the least that still cover every set along the facet normals of the enclosure
// (the support function of each set is a linear program). The result has no constraints. Not a
// batch.
//
// Syntax:
//           cZu = cz.unite(others);
//           cZu = cz.unite(others, method);
//           cZu = cz.unite(others, method, order);
//           cZu = cz.unite(S, method, order);
//           cZu = cz.unite(Z, method, order);
//           cZu = cz.unite(I, method, order);
//           cZu = cz.unite(p, method, order);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           others - list of constrained zonotopes of dimension n
//           S - constrained zonotope of dimension n
//           Z - zonotope of dimension n
//           I - interval of dimension n
//           p - point (n)
//           method - how the union is enclosed (optional):
//             "linprog" (default)   the iterative union, rescaled by a linear program
//             "tedrake"             Error::not_supported
//           order - the order to which the iterative union is reduced before it is rescaled, a
//             positive integer; optional, default none
//
// Outputs:
//           cZu - a constrained zonotope without constraints that contains the union
//
// Guarantee: outer
//
// See also: rescale, Zonotope::unite
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/blocks.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/con_zonotope/private/priv_held.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the union is refused: the method or the order (tedrake fails in CORA), a batch,
/// or another batch shape or dimension.
void aux_check_inputs(const ConZonotope &cz, const std::vector<ConZonotope> &others,
                      const std::string &method, std::optional<int> order) {
    if (method != "linprog" && method != "tedrake") {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'linprog' or 'tedrake', got '" + method + "'");
    }
    if (method == "tedrake") {
        CORA_FAIL(Error::not_supported, std::string("the method 'tedrake' fails in CORA and is not "
                                                    "supported"));
    }
    if (order && *order < 1) {
        CORA_FAIL(Error::wrong_value,
                  "the order must be a positive integer, got " + std::to_string(*order));
    }
    if (cz.c().ndim() != 1) {
        CORA_FAIL(Error::not_supported, std::string("it supports single sets, not a batch"));
    }
    for (const ConZonotope &S : others) {
        priv_check_pair(cz, S, true);
    }
}

/// The point p (n) as a set without generators.
ConZonotope aux_point(const Tensor &p) {
    return {p, zeros_block(p.expand_dims(-1), 0, p.size(-1))};
}


// The union ---------------------------------------------------------------------------------------

/// The union of cz and the sets (all valid) by "linprog".
ConZonotope aux_unite(const ConZonotope &cz, const std::vector<ConZonotope> &others,
                      std::optional<int> order) {
    std::vector<ConZonotope> sets{cz};
    sets.insert(sets.end(), others.begin(), others.end());

    // the zonotopes of the rescaled sets, enclosed pairwise
    std::vector<Zonotope> zonotopes;
    for (const ConZonotope &S : sets) {
        const ConZonotope r = S.A().numel() == 0 ? S : S.rescale();
        zonotopes.emplace_back(r.c(), r.generators());
    }
    const Zonotope iterative = zonotopes.front().unite(
        std::vector<Zonotope>(zonotopes.begin() + 1, zonotopes.end()), "iterative", order);

    // the support value of every set along every row of A, and the largest of them
    std::vector<HostConZonotope> hosts;
    hosts.reserve(sets.size());
    for (const ConZonotope &S : sets) {
        hosts.push_back(priv_host_con_zonotope(S));
    }
    const auto support = [&](const Tensor &A) {
        const int64_t k = A.shape()[0], n = A.shape()[1];
        const std::vector<double> rows = A.data();
        std::vector<double> d(std::size_t(k), -std::numeric_limits<double>::infinity());
        for (int64_t i = 0; i < k; ++i) {
            for (const HostConZonotope &H : hosts) {
                const auto range = priv_range(
                    H, std::vector<double>(rows.begin() + i * n, rows.begin() + (i + 1) * n));
                if (range) {
                    d[i] = std::max(d[i], range->second);
                }
            }
        }
        return Tensor::like(A, d, {k, 1});
    };
    const Zonotope Z = priv_union_linprog(iterative, support);
    // checked: it is proved to hold every set
    std::vector<HeldSet> held;
    for (const HostConZonotope &H : hosts) {
        held.push_back({H});
    }
    const Zonotope R = priv_proved_to_hold(Z, held);
    return {R.center(), R.generators()};
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Overloads ---------------------------------------------------------------------------------------

ConZonotope ConZonotope::unite(const std::vector<ConZonotope> &others, const std::string &method,
                               std::optional<int> order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, others, method, order);
    }

    // 1. the union
    return aux_unite(*this, others, order);
}

ConZonotope ConZonotope::unite(const ConZonotope &S, const std::string &method,
                               std::optional<int> order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, {S}, method, order);
    }

    // 1. the union
    return aux_unite(*this, {S}, order);
}

// a zonotope is a set without constraints
ConZonotope ConZonotope::unite(const Zonotope &Z, const std::string &method,
                               std::optional<int> order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, {ConZonotope(Z)}, method, order);
    }

    // 1. the union
    return aux_unite(*this, {ConZonotope(Z)}, order);
}

// and so is an interval
ConZonotope ConZonotope::unite(const Interval &I, const std::string &method,
                               std::optional<int> order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, {ConZonotope(I)}, method, order);
    }

    // 1. the union
    return aux_unite(*this, {ConZonotope(I)}, order);
}

// a point is a set without generators
ConZonotope ConZonotope::unite(const Tensor &p, const std::string &method,
                               std::optional<int> order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, {aux_point(p)}, method, order);
    }

    // 1. the point as a set
    const ConZonotope S = aux_point(p);
    // 2. the union
    return aux_unite(*this, {S}, order);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
