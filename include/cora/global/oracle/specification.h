// specification - the oracle's check of a specification on a set (CORALean)
//
// Syntax:
//           bool proved = lean::check_specification("safeSet", A, b, I);
//
// Meaning:
//           the specification {x | A x <= b} of kind "safeSet", "unsafeSet" or "invariant"
//           against an interval, zonotope, capsule or constrained polynomial zonotope: true proves
//           the set contained (safeSet, invariant) or disjoint from the specification's set
//           (unsafeSet); false says only that no proof was found
//
// See also: lean/request.h, cora/specification/specification.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/capsule.h"
#include "cora/global/oracle/con_poly_zono.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"

#include <string>
#include <vector>

namespace cora::lean {

/// Whether the oracle proves that the interval / zonotope satisfies the specification of the
/// polytope A x <= b (A is (p, n), b is (p, 1)).
bool check_specification(const std::string &kind, const Tensor &A, const Tensor &b,
                         const Interval &I);

/// Whether an interval or zonotope satisfies a specification of the given kind, as the oracle
/// checks it.
bool check_specification(const std::string &kind, const Tensor &A, const Tensor &b,
                         const Zonotope &Z);

/// The same check of a capsule.
bool check_specification(const std::string &kind, const Tensor &A, const Tensor &b,
                         const Capsule &C);

/// The same check of a constrained polynomial zonotope.
bool check_specification(const std::string &kind, const Tensor &A, const Tensor &b,
                         const ConPolyZono &S);

/// The operations on lists of specifications (`specification.lists`): the joined list, whether
/// the first is empty, and its parts of sets and of logic (`Specification.lists_spec`). Each
/// specification stands for itself by a label, of which those of logic begin with "logic".
struct SpecificationLists {
    /// The labels of the joined list.
    std::vector<std::string> added;
    /// Whether the first list is empty.
    bool isempty = false;
    /// The labels of the first list that are sets.
    std::vector<std::string> non_logic;
    /// The labels of the first list that are temporal logic.
    std::vector<std::string> logic;
};

/// The joined list of two lists of labels, and the parts of the first one.
SpecificationLists specification_lists(const std::vector<std::string> &first,
                                       const std::vector<std::string> &second);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
