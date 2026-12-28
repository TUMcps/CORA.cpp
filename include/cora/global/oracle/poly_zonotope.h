// poly_zonotope - lean::PolyZonotope, a polynomial zonotope computed by CORALean
//
// Syntax:
//           lean::PolyZonotope P(pZ);
//           P = P.plus(Z).linear_map(M).reduce(2);
//           P.gather();
//
// Parts:
//           the center c, the dependent generators G with the exponents (one column per
//           generator, as cora::sets::Exponents), the independent generators GI, the identifiers
//           and the error interval E that the sound float operations add; gather() returns the
//           exact part as a cora::sets::PolyZonotope, with every column as the oracle returns it
//
// See also: lean/request.h, cora/sets/poly_zonotope/poly_zonotope.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       13-November-2026
// Last update:   23-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

/// A polynomial zonotope of CORALean.
class PolyZonotope {
  public:
    // Construction --------------------------------------------------------------------------------

    /// The exact set (empty error interval) of a cora::sets::PolyZonotope, in the current dtype.
    PolyZonotope(const cora::sets::PolyZonotope &P);

    /// The polynomial zonotope of a center, generators, independent generators, an error interval
    /// and exponents.
    PolyZonotope(Tensor c, Tensor G, Tensor GI, Interval E, cora::sets::Exponents Exp,
                 std::vector<int64_t> id);

    /// CORA's constructor on the columns as given: equal exponent columns added, zero generators
    /// dropped, in the order of CORA's hash.
    static PolyZonotope construct(const cora::Tensor &c, const cora::Tensor &G,
                                  const cora::Tensor &GI, const cora::sets::Exponents &Exp,
                                  const std::vector<int64_t> &id);

    /// The polynomial zonotope of a zonotope or an interval (identity exponents, then the
    /// constructor).
    static PolyZonotope from_zonotope(const cora::sets::Zonotope &Z);
    /// Whether every dependent generator is one factor of its own to the power one
    /// (`polyZonotope.isItsZonotope`, `PolyZonotope.isZonotopeExponents`): then the set is its
    /// zonotope (`PolyZonotope.toSet_of_isZonotopeExponents`). exponents[i] holds the exponent of
    /// every factor in generator i.
    static bool is_its_zonotope(int64_t factors, const std::vector<std::vector<int>> &exponents);

    /// The polynomial zonotope of an interval.
    static PolyZonotope from_interval(const cora::sets::Interval &I);

    /// The center of the polynomial zonotope.
    const Tensor &center() const noexcept { return c_; }

    /// The dependent generators.
    const Tensor &generators() const noexcept { return G_; }

    /// The independent generators.
    const Tensor &independent_generators() const noexcept { return GI_; }

    /// The error interval.
    const Interval &error() const noexcept { return E_; }

    /// The exponent matrix.
    const cora::sets::Exponents &exponents() const noexcept { return Exp_; }

    /// The identifiers of the factors.
    const std::vector<int64_t> &ids() const noexcept { return id_; }


    // Operations ----------------------------------------------------------------------------------

    /// The sum with a polynomial zonotope (its factors independent), a zonotope, an interval or a
    /// point.
    PolyZonotope plus(const PolyZonotope &Q) const;

    /// The Minkowski sum of the polynomial zonotope and another set.
    PolyZonotope plus(const cora::sets::Zonotope &Z) const;

    /// The Minkowski sum of the polynomial zonotope and another set.
    PolyZonotope plus(const cora::sets::Interval &I) const;

    /// The Minkowski sum of the polynomial zonotope and another set.
    PolyZonotope plus(const cora::Tensor &v) const;

    /// M * P for a matrix M.
    PolyZonotope linear_map(const cora::Tensor &M) const;

    /// The polynomial of each coordinate by the powers of its row (CORA's
    /// evaluatePolyZonotopeNeuron after the fit): coeffs is (n, k + 1), lowest degree first.
    PolyZonotope eval_powers(const cora::Tensor &coeffs) const;

    /// CORA's center(P), exact_plus(P, Q) (over the sorted union of the identifiers, then the
    /// constructor) and cart_prod(P, Z) (the zonotope's generators independent).
    Tensor center_of() const;

    /// The sum that CORALean computes exactly, without enclosing.
    PolyZonotope exact_plus(const PolyZonotope &Q) const;

    /// The Cartesian product of the polynomial zonotope and another one.
    PolyZonotope cart_prod(const cora::sets::Zonotope &Z) const;
    /// CORA's isIntersecting_(P, S, 'approx') with a polytope: false (certain) if a row of S is
    /// violated by the interval enclosure of its image of zonotope(P), the equalities within tol.
    bool is_intersecting(const cora::sets::Polytope &S, double tol) const;
    /// CORA's splitDepFactor(P, id) and splitLongestGen(P): the halves [0, 1] and [-1, 0].
    std::pair<PolyZonotope, PolyZonotope> split_dep_factor(int64_t id) const;

    /// The two sets that split the longest generator.
    std::pair<PolyZonotope, PolyZonotope> split_longest_gen() const;

    /// CORA's quadMap(P, Q) as CORA.cpp computes it (PolyZonotope.quadMapCora): the products of
    /// [c G], CORA's three zonotope maps of the independent part, the constructor.
    PolyZonotope quad_map(const std::vector<Tensor> &Q) const;

    /// CORA.cpp's split(dim): the box of zonotope(P) halved along coordinate dim (0-based), each
    /// half a polynomial zonotope on fresh factors (`polyZonotope.split`); at a sound dtype the
    /// halves enclose CORA.cpp's.
    std::pair<PolyZonotope, PolyZonotope> split(int64_t dim) const;

    /// CORA's project(P, dims): the coordinates dims (0-based) of the center and of both blocks of
    /// generators, the exponents and the identifiers kept.
    PolyZonotope project(const std::vector<int64_t> &dims) const;

    /// CORA's compact(P): the generators of no factor added to the center, the factors no column
    /// reads dropped, the constructor again (`polyZonotope.compact`).
    PolyZonotope compact() const;

    /// CORA's reduce(P, 'girard', order) and enclose(P, Q).
    PolyZonotope reduce(int order) const;

    /// The polynomial zonotope that encloses this one and another one.
    PolyZonotope enclose(const PolyZonotope &Q) const;

    /// CORA's replaceId (without old_ids all of them), restoreId, rmId (the factors fixed to 1),
    /// onlyId (the part on ids alone, and the rest) and noIndep.
    PolyZonotope replace_id(const std::vector<int64_t> &old_ids,
                            const std::vector<int64_t> &new_ids) const;

    /// The set with the identifiers of its factors replaced.
    PolyZonotope replace_id(const std::vector<int64_t> &new_ids) const;

    /// The set with the given identifiers restored.
    PolyZonotope restore_id(const std::vector<int64_t> &ids) const;

    /// The set without the factors of the given identifiers.
    PolyZonotope rm_id(const std::vector<int64_t> &ids) const;

    /// The set that keeps only the factors of the given identifiers, and the rest.
    std::pair<PolyZonotope, PolyZonotope> only_id(const std::vector<int64_t> &ids) const;

    /// The set without independent generators.
    PolyZonotope no_indep() const;

    /// CORA's getSubset(P, ids, val) with numbers, and resolve(P, x, ids) (all identifiers, in
    /// ascending order, without ids): the factors at the values, constants in the center.
    PolyZonotope get_subset(const std::vector<int64_t> &ids, const cora::Tensor &val) const;


    // Factors -------------------------------------------------------------------------------------

    /// The set with the factors of the given identifiers resolved at the point x.
    PolyZonotope resolve(const cora::Tensor &x,
                         const std::optional<std::vector<int64_t>> &ids = std::nullopt) const;

    /// CORA's lift_ (the coordinates at dims), restructure (CORALean's: the independent part boxed
    /// and made dependent) and jacobian (along the factor with the identifier `id`).
    PolyZonotope lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// The set restructured into a canonical form.
    PolyZonotope restructure() const;

    /// The Jacobian of the set with respect to the factor id.
    PolyZonotope jacobian(int64_t id) const;

    /// CORA's sum(P, L) (the sets of L over the identifiers of P), linComb(P, Q) and convHull_(P,
    /// Q): the columns as the oracle orders them, nothing merged.
    PolyZonotope sum(const std::vector<PolyZonotope> &list) const;

    /// The linear combination of the set and another one.
    PolyZonotope linear_combination(const PolyZonotope &Q) const;

    /// The convex hull of the polynomial zonotope and another one.
    PolyZonotope convex_hull(const PolyZonotope &Q) const;

    /// Equal exponent columns added, nothing else dropped (CORALean's PolyZonotope.compactGens), of
    /// the set as it stands.
    PolyZonotope compact_gens() const;

    /// The entrywise product of the set and another one over the same identifiers (CORALean's
    /// PolyZonotope.mul): every pair of columns with the centers, the exponents added.
    PolyZonotope mul(const PolyZonotope &Q) const;

    /// CORA's matMap (this n x k, Q k x m, each stored column by column), cubMap(P, T) and
    /// partZonotope(P, ids).
    PolyZonotope matrix_map(const PolyZonotope &Q, int64_t n, int64_t k, int64_t m) const;

    /// The image under the cubic map with the tensors T.
    PolyZonotope cubic_map(const std::vector<std::vector<cora::Tensor>> &T) const;

    /// The part of the set that depends on the given factors.
    PolyZonotope part_zonotope(const std::vector<int64_t> &ids) const;

    /// CORA's outerApprox(P, tol, ids): the small generators boxed (CORALean's boxOut).
    PolyZonotope outer_approx(double tol, const std::vector<int64_t> &ids) const;

    /// The predicates at tolerance 0: isFullDim and representsa("point") are sufficient only,
    /// isequal is structural and in order (CORA.cpp's compares up to order: they agree there).
    bool is_bounded() const;

    /// Whether the polynomial zonotope has a nonempty interior.
    bool is_full_dim() const;

    /// Whether the polynomial zonotope equals another one.
    bool isequal(const PolyZonotope &Q) const;

    /// Whether the set represents a single point.
    bool representsa_point() const;

    /// CORA's zonotope(P) and interval(P), and the dimension.
    Zonotope zonotope() const;

    /// The interval enclosure of the polynomial zonotope.
    Interval interval() const;

    /// The dimension of the polynomial zonotope.
    int64_t dim() const;

    /// The exact part as a cora::sets::PolyZonotope, every column kept as it is; throws if the
    /// error interval is not empty.
    cora::sets::PolyZonotope gather() const;

    /// The polynomial zonotope as JSON, the wire format of the oracle.
    Json to_json() const;

    /// The polynomial zonotope of a JSON value of the wire format of the oracle.
    static PolyZonotope from_json(const std::string &dtype, const Json &j);

  private:
    Tensor c_, G_, GI_;
    Interval E_;
    cora::sets::Exponents Exp_;
    std::vector<int64_t> id_;
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
