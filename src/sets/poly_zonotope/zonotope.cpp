// zonotope - a zonotope that contains a polynomial zonotope
//
// A dependent generator whose exponents are all even only reaches [0, 1] of its length: half of it
// moves to the center and the other half stays a generator. A generator whose exponents are all 0
// is a constant and moves to the center whole. The other dependent generators and the independent
// generators stay as they are.
// The shape of the elements is kept; two axes give a matrix zonotope.
//
// The zonotope has identifiers (Zonotope::ids): a dependent generator that is one factor alone, of
// exponent 1, keeps that factor's identifier; every other generator gets a new one.
//
// Syntax:
//           Z = pZ.zonotope();
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//
// Outputs:
//           Z - the enclosing zonotope, with the center c plus the constants plus half of each
//             even generator, and the remaining generators (h' + q, n) with their identifiers
//
// Guarantee: outer
//
// See also: interval, reduce

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/zonotope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The kinds of dependent generators: an odd one stays, an even one is halved, a constant one
/// joins the center whole.
struct Kinds {
    std::vector<int64_t> keep, even;
    std::vector<char> constant;
};

/// The kind of each generator, by its exponent column.
Kinds aux_kinds(const Exponents &E) {
    Kinds out;
    out.constant.assign(E.size(), 0);
    for (std::size_t j = 0; j < E.size(); ++j) {
        const std::vector<int> &col = E[j];
        if (std::all_of(col.begin(), col.end(), [](int e) { return e == 0; })) {
            out.constant[j] = 1;
        } else {
            (priv_is_even(col) ? out.even : out.keep).push_back(int64_t(j));
        }
    }
    return out;
}

/// The center with the shift 0.5 * sum(Gquad), added from the last generator to the first.
Tensor aux_shifted_center(const Tensor &c, const Tensor &G, const Exponents &E,
                          const std::vector<char> &constant) {
    const int64_t n = c.shape()[0], h = int64_t(E.size());
    const std::vector<double> g = G.data(), cv = c.data();
    std::vector<double> shifted(static_cast<std::size_t>(n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        double shift = 0.0;
        for (int64_t j = h; j-- > 0;) {
            const double x = g[std::size_t(j * n + i)];
            shift = (constant[std::size_t(j)]          ? x
                     : priv_is_even(E[std::size_t(j)]) ? 0.5 * x
                                                       : 0.0) +
                    shift;
        }
        shifted[std::size_t(i)] = cv[std::size_t(i)] + shift;
    }
    return Tensor::like(c, shifted, {n});
}

/// The identifier of each of the h generators of the zonotope, the dependent ones of `columns`
/// first: that of the factor whose first power the column is, alone; new for the others.
std::vector<int64_t> aux_identifiers(const Exponents &E, const std::vector<int64_t> &id,
                                     const std::vector<int64_t> &columns, int64_t h) {
    std::vector<int64_t> out(static_cast<std::size_t>(h), 0);
    std::vector<std::size_t> open;
    std::set<int64_t> used;
    // the dependent columns of total degree 1 name their factor, each factor once
    for (std::size_t k = 0; k < out.size(); ++k) {
        std::size_t factor = 0;
        int64_t degree = 0;
        if (k < columns.size()) {
            const std::vector<int> &col = E[std::size_t(columns[k])];
            for (std::size_t i = 0; i < col.size(); ++i) {
                degree += col[i];
                factor = col[i] == 1 ? i : factor;
            }
        }
        if (degree == 1 && used.insert(id[factor]).second) {
            out[k] = id[factor];
        } else {
            open.push_back(k);
        }
    }
    // the others: new identifiers
    const std::vector<int64_t> fresh = priv_draw_ids(int64_t(open.size()));
    for (std::size_t i = 0; i < open.size(); ++i) {
        out[open[i]] = fresh[i];
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope PolyZonotope::zonotope() const {
    // check inputs
    InputChecks checks;

    // 1. that of the vectors, with the shape of the elements
    return with_shape_of(priv_zonotope(*this), *this);
}

Zonotope priv_zonotope(const PolyZonotope &S) {
    // check inputs
    InputChecks checks;

    // 1. the parts of the set
    const Tensor &c_ = S.center(), &G_ = S.generators(), &GI_ = S.independent_generators();
    const Exponents &E_ = S.exponents();
    // 2. odd generators stay, even ones are halved, constant ones join the center
    const Kinds kinds = aux_kinds(E_);
    // 3. nothing to halve or shift: the generators as they are
    if (kinds.even.empty() && kinds.keep.size() == std::size_t(S.num_dependent())) {
        const Tensor G = Tensor::concat({G_, GI_}, -2);
        return Zonotope(c_, G, aux_identifiers(E_, S.ids(), kinds.keep, G.size(-2)));
    }
    // 4. the center takes the shift
    const Tensor center = aux_shifted_center(c_, G_, E_, kinds.constant);
    // 5. the halved even generators
    const Tensor G_even =
        kinds.even.empty() ? G_.zeros_like({0, S.dim()}) : priv_rows(G_, kinds.even) * 0.5;
    // 6. the zonotope, the kept generators first
    const Tensor G = Tensor::concat({priv_rows(G_, kinds.keep), G_even, GI_}, -2);
    return Zonotope(center, G, aux_identifiers(E_, S.ids(), kinds.keep, G.size(-2)));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
