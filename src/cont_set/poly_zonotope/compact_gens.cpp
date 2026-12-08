// compact_gens - equal exponents of a polynomial zonotope added, nothing else dropped
//
// The dependent generators whose exponent columns are equal are added into the column of the least
// index. The sum of a coordinate runs over all columns from the last to the first, a column of
// another class adding 0 (CORALean's fiberDown, a masked sum). The factors, the positions of the
// kept columns and the independent generators stay, no zero generator is dropped, and a column with
// all exponents 0 stays a generator. Unlike the merge of the constructor (CORA's
// removeRedundantExponents) and compact, which fold the constants and drop the zero columns.
//
// Syntax:
//           S = pZ.compact_gens();
//
// Inputs:
//           -
//
// Outputs:
//           S - the same set with one column per distinct exponent column
//
// See also: compact

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       12-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the merge of CORALean's PolyZonotope.compactGens, which keeps every column.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/settings.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The generators of each exponent column merged: the columns (n numbers each) and exponents.
struct Merged {
    std::vector<double> columns;
    Exponents E;
};

/// The first column of each class of equal exponent columns.
std::vector<int64_t> aux_representatives(const std::vector<int64_t> &rep) {
    std::vector<int64_t> kept;
    for (std::size_t j = 0; j < rep.size(); ++j) {
        if (rep[j] == int64_t(j)) {
            kept.push_back(int64_t(j));
        }
    }
    return kept;
}

/// The sums of the classes of generators (rows (h, n) in g), each from the last member to the first
/// (masked zeros add nothing).
Merged aux_merge_classes(const std::vector<double> &g, int64_t n, const Exponents &E_,
                         const std::vector<int64_t> &rep, const std::vector<int64_t> &kept) {
    const int64_t h = int64_t(rep.size());
    const auto k = kept.size();
    std::vector<std::vector<int64_t>> members(k);
    std::vector<std::size_t> slot(static_cast<std::size_t>(h));
    for (std::size_t t = 0; t < k; ++t) {
        slot[std::size_t(kept[t])] = t;
    }
    for (int64_t l = 0; l < h; ++l) {
        members[slot[std::size_t(rep[std::size_t(l)])]].push_back(l);
    }
    // the sums, class by class
    Merged out;
    out.columns.resize(std::size_t(n) * k);
    for (std::size_t t = 0; t < k; ++t) {
        out.E.push_back(E_[std::size_t(kept[t])]);
        for (int64_t i = 0; i < n; ++i) {
            double sum = 0;
            for (std::size_t m = members[t].size(); m-- > 0;) {
                sum = g[std::size_t(members[t][m] * n + i)] + sum;
            }
            out.columns[t * std::size_t(n) + std::size_t(i)] = sum;
        }
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::compact_gens() const {
    // check inputs
    InputChecks checks;

    // 1. the least column of each exponent column
    const std::vector<int64_t> rep = priv_least_equal_column(E_);
    // 2. the columns that stay
    const std::vector<int64_t> kept = aux_representatives(rep);
    // 3. nothing to merge
    if (int64_t(kept.size()) == num_dependent()) {
        return *this;
    }
    // 4. the sums of the equal columns
    Merged merged = aux_merge_classes(G_.data(), dim(), E_, rep, kept);
    // 5. the set with the merged generators
    return {c_,  Tensor::like(G_, merged.columns, {int64_t(kept.size()), dim()}),
            GI_, std::move(merged.E),
            id_, detail::Verbatim{}};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
