// reduce - a polynomial zonotope with fewer generators that contains the set
//
// If the dependent and independent generators together number more than order * n, the order * n -
// n longest stay, where a dependent generator whose exponents are all even counts at half its
// length. The others are enclosed by a zonotope reduced to order 1 (by "girard" or the method
// given); its center joins the center and its generators the independent ones. Factors that no
// generator uses go. "adaptive" and the "approxdep_" variants, which drop the independent
// generators, are refused.
//
// Syntax:
//           S = pZ.reduce();
//           S = pZ.reduce(order);
//           S = pZ.reduce(method);
//           S = pZ.reduce(method, order);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           method - a method of Zonotope::reduce, any string that cora::choices lists
//           order - the zonotope order, at least 1 without a method (Error::wrong_value
//             otherwise); optional, default 1
//
// Outputs:
//           S - a polynomial zonotope that contains the set, with at most order * n generators
//
// Guarantee: outer
//
// See also: outer_approx, zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The steps ---------------------------------------------------------------------------------------

/// The squared lengths of the dependent and independent generators, an even dependent generator at
/// half its length.
std::vector<double> aux_lengths(const PolyZonotope &S) {
    const int64_t n = S.dim(), h = S.num_dependent(), m = h + S.independent_generators().shape()[0];
    const std::vector<double> g =
        Tensor::concat({S.generators(), S.independent_generators()}, -2).data(); // (m, n)
    std::vector<double> len(static_cast<std::size_t>(m), 0.0);
    for (int64_t j = 0; j < m; ++j) {
        const double w = (j < h && priv_is_even(S.exponents()[std::size_t(j)])) ? 0.25 : 1.0;
        for (int64_t i = 0; i < n; ++i) {
            len[std::size_t(j)] += w * g[std::size_t(j * n + i)] * g[std::size_t(j * n + i)];
        }
    }
    return len;
}

/// The generators that are boxed and those that stay, dependent and independent ones apart.
struct Split {
    std::vector<int64_t> boxed_dep, boxed_ind, kept_dep, kept_ind;
};

/// The order * n - n longest generators stay (a stable sort), the others are boxed.
Split aux_split(const std::vector<double> &len, int64_t h, int64_t q, std::size_t keep) {
    const auto m = int64_t(len.size());
    std::vector<int64_t> by_length(static_cast<std::size_t>(m));
    std::iota(by_length.begin(), by_length.end(), 0);
    std::stable_sort(by_length.begin(), by_length.end(), [&](int64_t a, int64_t b) {
        return len[std::size_t(a)] > len[std::size_t(b)];
    });
    Split sp;
    std::vector<char> boxed(static_cast<std::size_t>(m), 0);
    // the generators after the first order * n - n by length are boxed
    for (std::size_t k = keep; k < by_length.size(); ++k) {
        boxed[std::size_t(by_length[k])] = 1;
        if (by_length[k] < h) {
            sp.boxed_dep.push_back(by_length[k]);
        } else {
            sp.boxed_ind.push_back(by_length[k] - h);
        }
    }
    for (int64_t j = 0; j < h; ++j) {
        if (!boxed[std::size_t(j)]) {
            sp.kept_dep.push_back(j);
        }
    }
    for (int64_t j = 0; j < q; ++j) {
        if (!boxed[std::size_t(h + j)]) {
            sp.kept_ind.push_back(j);
        }
    }
    return sp;
}

/// The exponents of the columns.
Exponents aux_exponents_of(const Exponents &E, const std::vector<int64_t> &columns) {
    Exponents out;
    for (const int64_t j : columns) {
        out.push_back(E[std::size_t(j)]);
    }
    return out;
}

/// The set with too many generators: the shortest ones enclosed by a zonotope of order 1, whose
/// center and generators join.
PolyZonotope aux_box_shortest(const PolyZonotope &S, const std::string &method, std::size_t keep) {
    const int64_t h = S.num_dependent(), q = S.independent_generators().shape()[0];
    const Tensor &G = S.generators(), &GI = S.independent_generators();
    const Split sp = aux_split(aux_lengths(S), h, q, keep);
    const PolyZonotope rest(S.center().zeros_like(), priv_rows(G, sp.boxed_dep),
                            priv_rows(GI, sp.boxed_ind),
                            aux_exponents_of(S.exponents(), sp.boxed_dep), S.ids());
    const Zonotope box = rest.zonotope().reduce(method, 1.0);
    return PolyZonotope(S.center() + box.center(), priv_rows(G, sp.kept_dep),
                        Tensor::concat({priv_rows(GI, sp.kept_ind), box.generators()}, -2),
                        aux_exponents_of(S.exponents(), sp.kept_dep), S.ids());
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::reduce are wrong.
void aux_check_inputs(int order) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value, "the order must be at least 1, got " + std::to_string(order));
    }
}

/// Raises if the inputs of PolyZonotope::reduce with a method are wrong.
void aux_check_inputs(const std::string &method, double order) {
    if (method.rfind("approxdep_", 0) == 0) {
        CORA_FAIL(Error::not_supported,
                  "'" + method +
                      "' drops the independent generators, so its result does not "
                      "contain the set");
    }
    if (method == "adaptive") {
        CORA_FAIL(Error::not_supported, "'adaptive' is the reduction of the reachability "
                                        "algorithm alg::PolynomializationAdaptive only");
    }
    if (!(std::isfinite(order) && order >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "the order must be a finite number that is not negative, got " +
                      format_number(order));
    }
}

/// The set without the factors that no generator uses.
PolyZonotope aux_used_factors(const PolyZonotope &S) {
    Exponents E = S.exponents();
    std::vector<int64_t> id = S.ids();
    priv_drop_unused_ids(E, id);
    return {S.center(), S.generators(), S.independent_generators(), std::move(E), std::move(id)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::reduce(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(order);
    }

    // 1. too many generators: the shortest ones are enclosed by a box, Girard's zonotope
    const int64_t m = num_dependent() + GI_.shape()[0];
    // 2. the order * n - n longest stay
    const PolyZonotope out =
        m > dim() * order ? aux_box_shortest(*this, "girard", std::size_t(dim() * order - dim()))
                          : *this;
    // 3. the factors that no generator uses go
    return with_shape_of(aux_used_factors(out), *this);
}

PolyZonotope PolyZonotope::reduce(const std::string &method, double order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, order);
    }

    // 1. too many generators: the shortest ones are enclosed by a zonotope of the method
    const double target = double(dim()) * order;
    const auto m = double(num_dependent() + GI_.shape()[0]);
    const PolyZonotope out =
        m > target
            ? aux_box_shortest(*this, method,
                               std::size_t(std::max(0.0, std::floor(target - double(dim())))))
            : *this;
    // 2. the factors that no generator uses go
    return with_shape_of(aux_used_factors(out), *this);
}

Set PolyZonotope::reduce_impl(int order) const { return reduce(order); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
