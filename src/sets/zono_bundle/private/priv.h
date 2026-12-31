// priv - the private helpers of the zonotope-bundle operations
//
// Not for callers of the class: the operations of the class use them. The linear programs run on
// the host, on one (unbatched) set.
//
// Syntax:
//           priv_check_members(Zs);
//           bool empty = priv_bundle_is_empty(bundle);
//           bool apart = priv_bundle_proved_disjoint(bundle);
//
// See also: zono_bundle.h

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/zono_bundle/methods.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {
// Checks ------------------------------------------------------------------------------------------

/// Why the list is no bundle, if it is none: it is empty, or the zonotopes differ in dimension or
/// batch shape. The constructor raises it.
void priv_check_members(const std::vector<Zonotope> &zonotopes);

/// Why `bundle` and a set of dimension n whose tensors are like `like` cannot be combined by the
/// operation `who`, if they cannot: the dimension (unless `same_dimension` is false, for a
/// product) or the batch shape differs.
void priv_check_operand(const ZonoBundle &bundle, int64_t n, const Tensor &like,
                        bool same_dimension = true);

/// Why a linear program per set cannot run on a set whose tensors are like `like` (a batch), if it
/// cannot: Error::not_supported.
void priv_check_batch(const Tensor &like);


// Parallelotopes ----------------------------------------------------------------------------------

/// The n longest generators (rows, by the 2-norm; equal lengths in their order) of G (h, n) as the
/// rows of (n, n), longest first; zero rows where h < n.
Tensor priv_longest_rows(const Tensor &G);

/// A parallelotope in the directions of the rows of `rows` (n, n) (the axes where they have no
/// certified inverse) around the intersection of the members.
Zonotope priv_enclosing_parallelotope(const std::vector<Zonotope> &members, const Tensor &rows);

/// The inverse of A (n, n) by priv_basis_inverse, and whether the largest row sum of |I - A inv| is
/// at most 1/2 (the check of a basis; `left` checks inv A instead).
std::pair<Tensor, bool> priv_checked_inverse(const Tensor &A, bool left);


// Linear programs ---------------------------------------------------------------------------------

/// Whether no point lies in all members of the bundle.
bool priv_bundle_is_empty(const ZonoBundle &bundle);

/// Whether it is proved in exact arithmetic that no point lies in all members of the bundle;
/// false where nothing is proved.
bool priv_bundle_proved_disjoint(const ZonoBundle &bundle);

/// Fails while the programs are checked unless the points (N, n) or (n) are proved to lie in the
/// intersection of the members up to rounding.
void priv_require_in_bundle(const ZonoBundle &bundle, const Tensor &points);

/// Whether the constrained zonotope A lies in the zonotope B (plus tol, as within_tol): the
/// support function of A along every facet normal of B stays below the facet's offset. An empty A
/// lies in everything.
bool priv_con_zonotope_in_zonotope(const ConZonotope &A, const Zonotope &B, double tol);

/// ZonoBundle::contains by a method of the library, after its checks (contains.cpp): by the
/// polytope of the bundle, for points by every member, or by the intersection of the members.
Mask priv_contains_by(const ZonoBundle &bundle, const methods::BundleOperand &S, bool polytope,
                      bool members, double tol);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
