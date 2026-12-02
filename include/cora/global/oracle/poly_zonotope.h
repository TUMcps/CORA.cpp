// poly_zonotope - lean::PolyZonotope, a polynomial zonotope computed by CORALean
//
// Syntax:
//           lean::PolyZonotope P(pZ);   P = P.plus(Z).linear_map(M).reduce(2);   P.gather();
//
// Operations:
//           one method per `polyZonotope.*` op of the oracle, named as CORA.cpp names CORA's;
//           the constructor of CORA is `construct`, which takes the columns as given
//
// Parts:
//           the center c, the dependent generators G with the exponents (one column per
//           generator, as cora::Exponents), the independent generators GI, the identifiers and
//           the error box E that the sound float operations add; gather() returns the exact
//           part as a cora::PolyZonotope, with every column as the oracle returns it
//
// See also: lean/request.h, cora/cont_set/poly_zonotope/poly_zonotope.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       13-November-2026
// Last update:   23-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::lean {

class PolyZonotope {
  public:
    // Construction --------------------------------------------------------------------------------

    /// The exact set (empty error box) of a cora::PolyZonotope, in the current dtype.
    PolyZonotope(const cora::PolyZonotope &P);

    PolyZonotope(Tensor c, Tensor G, Tensor GI, Interval E, cora::Exponents Exp,
                 std::vector<int64_t> id);

    /// CORA's constructor on the columns as given: equal exponent columns added, zero generators
    /// dropped, in the order of CORA's hash.
    static PolyZonotope construct(const cora::Tensor &c, const cora::Tensor &G,
                                  const cora::Tensor &GI, const cora::Exponents &Exp,
                                  const std::vector<int64_t> &id);

    /// The polynomial zonotope of a zonotope or a box (identity exponents, then the constructor).
    static PolyZonotope from_zonotope(const cora::Zonotope &Z);
    static PolyZonotope from_interval(const cora::Interval &I);

    const Tensor &center() const noexcept { return c_; }
    const Tensor &generators() const noexcept { return G_; }
    const Tensor &independent_generators() const noexcept { return GI_; }
    const Interval &error() const noexcept { return E_; }
    const cora::Exponents &exponents() const noexcept { return Exp_; }
    const std::vector<int64_t> &ids() const noexcept { return id_; }


    // Operations ----------------------------------------------------------------------------------

    /// The sum with a polynomial zonotope (its factors independent), a zonotope, a box or a point.
    PolyZonotope plus(const PolyZonotope &Q) const;
    PolyZonotope plus(const cora::Zonotope &Z) const;
    PolyZonotope plus(const cora::Interval &I) const;
    PolyZonotope plus(const cora::Tensor &v) const;

    /// M * P for a matrix M.
    PolyZonotope linear_map(const cora::Tensor &M) const;

    /// The polynomial of each coordinate by the powers of its row (CORA's
    /// evaluatePolyZonotopeNeuron after the fit): coeffs is (n, k + 1), lowest degree first.
    PolyZonotope eval_powers(const cora::Tensor &coeffs) const;

    /// CORA's center(P), exact_plus(P, Q) (over the sorted union of the identifiers, then the
    /// constructor) and cart_prod(P, Z) (the zonotope's generators independent).
    Tensor center_of() const;
    PolyZonotope exact_plus(const PolyZonotope &Q) const;
    PolyZonotope cart_prod(const cora::Zonotope &Z) const;
    /// CORA's isIntersecting_(P, S, 'approx') with a polytope: false (certain) if a row of S is
    /// violated by the box of its image of zonotope(P), the equalities within tol.
    bool is_intersecting(const cora::Polytope &S, double tol) const;
    /// CORA's splitDepFactor(P, id) and splitLongestGen(P): the halves [0, 1] and [-1, 0].
    std::pair<PolyZonotope, PolyZonotope> split_dep_factor(int64_t id) const;
    std::pair<PolyZonotope, PolyZonotope> split_longest_gen() const;

    /// CORA's quadMap(P, Q) as CORA.cpp computes it (PolyZonotope.quadMapCora): the products of
    /// [c G], CORA's three zonotope maps of the independent part, the constructor.
    PolyZonotope quad_map(const std::vector<Tensor> &Q) const;

    /// CORA's project(P, dims): the coordinates dims (0-based) of the center and of both blocks of
    /// generators, the exponents and the identifiers kept.
    PolyZonotope project(const std::vector<int64_t> &dims) const;

    /// CORA's compact(P): the generators of no factor added to the center, the factors no column
    /// reads dropped, the constructor again (`polyZonotope.compact`).
    PolyZonotope compact() const;

    /// CORA's reduce(P, 'girard', order) and enclose(P, Q).
    PolyZonotope reduce(int order) const;
    PolyZonotope enclose(const PolyZonotope &Q) const;

    /// CORA's replaceId (without old_ids all of them), restoreId, rmId (the factors fixed to 1),
    /// onlyId (the part on ids alone, and the rest) and noIndep.
    PolyZonotope replace_id(const std::vector<int64_t> &old_ids,
                            const std::vector<int64_t> &new_ids) const;
    PolyZonotope replace_id(const std::vector<int64_t> &new_ids) const;
    PolyZonotope restore_id(const std::vector<int64_t> &ids) const;
    PolyZonotope rm_id(const std::vector<int64_t> &ids) const;
    std::pair<PolyZonotope, PolyZonotope> only_id(const std::vector<int64_t> &ids) const;
    PolyZonotope no_indep() const;

    /// CORA's getSubset(P, ids, val) with numbers, and resolve(P, x, ids) (all identifiers, in
    /// ascending order, without ids): the factors at the values, constants in the center.
    PolyZonotope get_subset(const std::vector<int64_t> &ids, const cora::Tensor &val) const;
    PolyZonotope resolve(const cora::Tensor &x,
                         const std::optional<std::vector<int64_t>> &ids = std::nullopt) const;

    /// CORA's lift_ (the coordinates at dims), restructure (CORALean's: the independent part boxed
    /// and made dependent) and jacobian (along the factor with the identifier `id`).
    PolyZonotope lift(int64_t N, const std::vector<int64_t> &dims) const;
    PolyZonotope restructure() const;
    PolyZonotope jacobian(int64_t id) const;

    /// CORA's sum(P, L) (the sets of L over the identifiers of P), linComb(P, Q) and convHull_(P,
    /// Q): the columns as the oracle orders them, nothing merged.
    PolyZonotope sum(const std::vector<PolyZonotope> &list) const;
    PolyZonotope linear_combination(const PolyZonotope &Q) const;
    PolyZonotope convex_hull(const PolyZonotope &Q) const;

    /// CORA's matMap (this n x k, Q k x m, each stored column by column), cubMap(P, T) and
    /// partZonotope(P, ids).
    PolyZonotope matrix_map(const PolyZonotope &Q, int64_t n, int64_t k, int64_t m) const;
    PolyZonotope cubic_map(const std::vector<std::vector<cora::Tensor>> &T) const;
    PolyZonotope part_zonotope(const std::vector<int64_t> &ids) const;

    /// CORA's outerApprox(P, tol, ids): the small generators boxed (CORALean's boxOut).
    PolyZonotope outer_approx(double tol, const std::vector<int64_t> &ids) const;

    /// The predicates at tolerance 0: isFullDim and representsa("point") are sufficient only,
    /// isequal is structural and in order (CORA.cpp's compares up to order: they agree there).
    bool is_bounded() const;
    bool is_full_dim() const;
    bool isequal(const PolyZonotope &Q) const;
    bool representsa_point() const;

    /// CORA's zonotope(P) and interval(P), and the dimension.
    Zonotope zonotope() const;
    Interval interval() const;
    int64_t dim() const;

    /// The exact part as a cora::PolyZonotope, every column kept as it is; throws if the error
    /// box is not empty.
    cora::PolyZonotope gather() const;

    Json to_json() const;
    static PolyZonotope from_json(const std::string &dtype, const Json &j);

  private:
    Tensor c_, G_, GI_;
    Interval E_;
    cora::Exponents Exp_;
    std::vector<int64_t> id_;
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
