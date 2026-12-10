// priv - the private helpers of the polynomial-zonotope operations
//
// Not for callers of the class: the operations of the polynomial zonotope use them. They work on
// the exponent matrices and the identifiers on the host; the generators stay tensors.
//
// Syntax:
//           MergedColumns m = priv_merge_columns(G, E);
//           Union u = priv_merge_ids(id1, id2);
//           std::vector<Tensor> V = priv_plane_pieces(S);
//
// See also: poly_zonotope.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: global/functions/helper/sets/contSet/polyZonotope/removeRedundantExponents.m
// CORA: global/functions/helper/sets/contSet/polyZonotope/mergeExpMatrix.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

/// The generators and exponents after the merge of equal columns.
struct MergedColumns {
    Tensor G;
    Exponents E;
};

/// The hash vector rand(1, p) of a Mersenne twister seeded as MATLAB's RandStream('mt19937ar',
/// 'Seed', 0), which merge_columns multiplies with the exponents to order the columns.
std::vector<double> priv_hash_vector(std::size_t p);

/// Merges the columns of equal exponents: they add up (last row to first), zero generators go, the
/// generator rows are in the order of the hash (singles first, then the sums).
MergedColumns priv_merge_columns(const Tensor &G, const Exponents &E);

/// The identifiers of two sets as one sorted list, and for each set the position of its
/// identifiers in it.
struct MergedIds {
    std::vector<int64_t> id;
    std::vector<std::size_t> position1, position2;
};
MergedIds priv_merge_ids(const std::vector<int64_t> &id1, const std::vector<int64_t> &id2);

/// The exponents E over the merged identifiers: the exponent of an identifier that the set does
/// not have is 0. `position` is the place of each of its identifiers.
Exponents priv_extend_exponents(const Exponents &E, const std::vector<std::size_t> &position,
                                std::size_t rows);

/// Removes the identifiers that no generator uses (all exponents 0): E and id shrink.
void priv_drop_unused_ids(Exponents &E, std::vector<int64_t> &id);

/// The identifiers 1, ..., p (the default, and the choice after a block operation).
std::vector<int64_t> priv_ids(int64_t p);

/// `count` new identifiers from the process-wide counter: consecutive, none returned before and
/// none above which a constructor was given an identifier (PolyZonotope::fresh_ids).
std::vector<int64_t> priv_draw_ids(int64_t count);

/// The counter counts on above the identifiers id of a new set: no later draw is one of them.
void priv_reserve_ids(const std::vector<int64_t> &id);

/// The rows of G (h, n) at the indices, in that order (k, n).
Tensor priv_rows(const Tensor &G, const std::vector<int64_t> &index);

/// For each exponent column, the least index of a column equal to it (a column that is the first of
/// its kind is its own).
std::vector<int64_t> priv_least_equal_column(const Exponents &E);

/// Whether all exponents of the column are even (such a generator only reaches [0, 1]).
bool priv_is_even(const std::vector<int> &exponents);

/// The set with its generators of exponent 0 (a constant) moved into the center.
PolyZonotope priv_fold_constants(const PolyZonotope &set);

/// The set after a substitution: the columns of equal exponents merged, the generators of exponent
/// 0 added to the center, the identifiers no generator uses dropped.
PolyZonotope priv_merged_set(const Tensor &c, const Tensor &G, const Tensor &GI, const Exponents &E,
                             const std::vector<int64_t> &id);

/// The position of the identifier in ids, -1 if it is not there.
int64_t priv_find_id(const std::vector<int64_t> &ids, int64_t id);

/// The identifiers ids followed by `count` new ones from the process-wide counter
/// (PolyZonotope::fresh_ids), which no other set has.
std::vector<int64_t> priv_append_fresh_ids(const std::vector<int64_t> &ids, int64_t count);

/// The exponent columns of [c, G]: a column of zeros for the center, then those of E, over `rows`
/// identifiers.
Exponents priv_extended_exponents(const Exponents &E, std::size_t rows);

/// The exponents E of p factors with k new factors: the old columns padded with zeros, then one
/// unit column per new factor.
Exponents priv_padded_exponents(const Exponents &E, std::size_t p, int64_t k);

/// The rounding absorbed at an empty error box: the independent generators and one zero
/// column per coordinate become dependent generators, each on a new factor. Nothing is merged.
PolyZonotope priv_absorb_rounding(const PolyZonotope &set);

/// The independent block of a linear combination: the half-sums
/// of the rows of A and B, then the half-differences, the surplus rows of the longer one copied.
Tensor priv_pair_independent(const Tensor &A, const Tensor &B);

/// The matrix product A B (..., r, k) x (..., k, c) with every entry summed from the last term to
/// the first (the sum nests to the right), on every backend: the batch axes
/// broadcast, a term is one product, and the sum starts at zero.
Tensor priv_matmul_nested(const Tensor &A, const Tensor &B);

/// The coordinatewise product of two sets over the same identifiers, rounded at nearest:
/// a generator per pair of columns of [c, G], the first slower, exponents added, center 0. Neither
/// set has independent generators.
PolyZonotope priv_multiply(const PolyZonotope &a, const PolyZonotope &b);

/// The exponents of two blocks of factors side by side: the columns of E1 padded below by p2
/// zeros, then those of E2 padded above by p1 zeros.
Exponents priv_block_exponents(const Exponents &E1, int64_t p1, const Exponents &E2, int64_t p2);

/// The generator rows G (h, n) and exponents E with factor k replaced by cen + rad x_k: column i
/// becomes the max_e + 1 columns of its binomial terms (i slower, the power j of x_k faster), none
/// merged; a zero term is +0.
struct ExpandedColumns {
    Tensor G;
    Exponents E;
};
ExpandedColumns priv_get_subset_expand(const Tensor &G, const Exponents &E, std::size_t k,
                                       double cen, double rad);

/// The vertices (p, 2) of the zonotopes of the pieces of a planar set after four halvings along
/// the longest generator: their union keeps the shape of the set (priv_plane_pieces.cpp).
std::vector<Tensor> priv_plane_pieces(const PolyZonotope &S);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
