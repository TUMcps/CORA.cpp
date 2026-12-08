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
//           cZu = cz.unite(S);
//           cZu = cz.unite(S, method);
//           cZu = cz.unite(S, method, order);
//           cZu = cz.unite(Z);
//           cZu = cz.unite(Z, method);
//           cZu = cz.unite(Z, method, order);
//           cZu = cz.unite(I);
//           cZu = cz.unite(I, method);
//           cZu = cz.unite(I, method, order);
//           cZu = cz.unite(p);
//           cZu = cz.unite(p, method);
//           cZu = cz.unite(p, method, order);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           others - list of constrained zonotopes of dimension n
//           S - constrained zonotope of dimension n
//           Z - zonotope of dimension n
//           I - box of dimension n
//           p - point (n)
//           method - how the union is enclosed:
//             "linprog" (default)   the iterative union, rescaled by a linear program
//             "tedrake"             Error::not_supported
//           order - a reduction of the result; any value is Error::not_supported; default none
//
// Outputs:
//           cZu - a constrained zonotope without constraints that contains the union
//
// See also: rescale, Zonotope::unite
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "global/blocks.h"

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
                  "unite: the method must be 'linprog' or 'tedrake', got '" + method + "'");
    }
    if (method == "tedrake") {
        CORA_FAIL(Error::not_supported,
                  std::string("unite: the method 'tedrake' fails in CORA and is not "
                              "supported"));
    }
    if (order) {
        CORA_FAIL(Error::not_supported,
                  std::string("unite: reducing the order needs the reduction methods "
                              "'methC' and 'pca', which are not supported"));
    }
    if (cz.c().ndim() != 1) {
        CORA_FAIL(Error::not_supported, std::string("unite: it supports single sets, not a batch"));
    }
    for (const ConZonotope &S : others) {
        priv_check_pair("unite", cz, S, true);
    }
}

/// The point p (n) as a set without generators.
ConZonotope aux_point(const Tensor &p) {
    return {p, zeros_block(p.expand_dims(-1), 0, p.size(-1))};
}


// The union ---------------------------------------------------------------------------------------

/// The union of cz and the sets (all valid) by "linprog".
ConZonotope aux_unite(const ConZonotope &cz, const std::vector<ConZonotope> &others) {
    std::vector<ConZonotope> sets{cz};
    sets.insert(sets.end(), others.begin(), others.end());

    // the zonotopes of the rescaled sets, enclosed pairwise
    std::vector<Zonotope> zonotopes;
    for (const ConZonotope &S : sets) {
        const ConZonotope r = S.A().numel() == 0 ? S : S.rescale();
        zonotopes.emplace_back(r.c(), r.generators());
    }
    const Zonotope iterative = zonotopes.front().unite(
        std::vector<Zonotope>(zonotopes.begin() + 1, zonotopes.end()), "iterative");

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
    return {Z.center(), Z.generators()};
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
    return aux_unite(*this, others);
}

ConZonotope ConZonotope::unite(const ConZonotope &S, const std::string &method,
                               std::optional<int> order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, {S}, method, order);
    }

    // 1. the union
    return aux_unite(*this, {S});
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
    return aux_unite(*this, {ConZonotope(Z)});
}

// and so is a box
ConZonotope ConZonotope::unite(const Interval &I, const std::string &method,
                               std::optional<int> order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, {ConZonotope(I)}, method, order);
    }

    // 1. the union
    return aux_unite(*this, {ConZonotope(I)});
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
    return aux_unite(*this, {S});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
