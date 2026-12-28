// con_poly_zono - the class of constrained polynomial zonotopes
//
//           cPZ = {c + sum_j a^E_j g_j + sum_k b_k gi_k | a_i, b_k in [-1, 1], A mu(a) = b}
//
// The dependent generators g_j carry the monomials a^E_j = prod_i a_i^E[j][i] of the factors a_i,
// the independent ones gi_k the factors b_k. The constraint holds the equations A mu(a) = b on the
// monomials mu_t(a) = prod_i a_i^EC[t][i] of the dependent factors. The set is stored as the
// polynomial zonotope of c, G, E, GI and id, and the polynomial constraints A, b, EC. It is a
// single set (no batch). An operation merges nothing unless it says so (compact, reduce).
//
// Syntax:
//           ConPolyZono cPZ(c, G, E, A, b, EC, GI, id);
//           ConPolyZono cPZ(poly, cons);
//           ConPolyZono cPZ(Z);
//           ConPolyZono cPZ(poly);
//           ConPolyZono cPZ(cz);
//           ConPolyZono cPZ(ell);
//           ConPolyZono cPZ(I);
//           ConPolyZono cPZ = ConPolyZono::empty(n);
//           ConPolyZono cPZ = ConPolyZono::origin(n);
//
// Inputs:
//           c - center (n)
//           G - dependent generators (h, n), one per row
//           E - exponents (h, p) of the dependent generators over the p factors
//           A - coefficients of the constraint monomials (m, q), one row per equation
//           b - right-hand sides of the constraints (m)
//           EC - exponents (q, p) of the q constraint monomials
//           GI - independent generators (r, n), one per row
//           id - identifiers of the p factors (p)
//           poly - a polynomial zonotope of dimension n
//           cons - the polynomial constraints on the p factors of poly
//             (Error::wrong_input_in_constructor if their number differs)
//           Z - a zonotope of dimension n, not a batch
//           cz - a constrained zonotope of dimension n, not a batch
//           ell - an ellipsoid of dimension n, single and not empty
//           I - an interval of dimension n, not empty and not an interval matrix
//           n - the dimension
//
// Outputs:
//           cPZ - the constrained polynomial zonotope of the data, kept as given; the one of Z, cz
//             or I, whose generators are dependent on the identity exponents; the one of poly
//             without constraint; the empty set (the constraint 0 = 1); the set {0}
//
// See also: poly_zonotope/poly_zonotope.h, poly_level_set/poly_level_set.h
//
// References:
//    [1] N. Kochdumper, M. Althoff. "Constrained polynomial zonotopes", Acta Informatica, 2023.

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/conPolyZono.m
// CORA: contSet/@conPolyZono/dim.m
// CORA: contSet/@conPolyZono/center.m
// CORA: contSet/@conPolyZono/isBounded.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_level_set/poly_level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

class SpectraShadow;
class Capsule;
class Ellipsoid;
class Polytope;
class Taylm;

/// The constrained polynomial zonotope {c + G x^E + GI y | A x^R = b}: a polynomial zonotope cut by
/// polynomial equalities.
class ConPolyZono : public ContSet {
  private:
    // Data ----------------------------------------------------------------------------------------

    PolyZonotope poly_; ///< the polynomial zonotope before the constraints
    PolyLevelSet cons_; ///< the polynomial constraints on its dependent factors

  public:
    /// The class id of ConPolyZono.
    static constexpr ClassId kClassId = ClassId::con_poly_zono;


    // Construction --------------------------------------------------------------------------------

    /// The set of the center c (n), the dependent generator rows G (h, n) with the exponents E,
    /// the constraint rows A (m, q), b (m) with the monomial exponents EC, the independent
    /// generator rows GI (r, n) and the identifiers id (p) of the factors, kept as given.
    ConPolyZono(Tensor c, Tensor G, Exponents E, Tensor A, Tensor b, Exponents EC, Tensor GI,
                const std::vector<int64_t> &id);

    /// The polynomial zonotope poly constrained by cons (on the dependent factors of poly).
    ConPolyZono(PolyZonotope poly, PolyLevelSet cons);


    // Basic ---------------------------------------------------------------------------------------

    /// The polynomial zonotope part of the set.
    const PolyZonotope &poly_part() const noexcept { return poly_; }

    /// The polynomial equality constraints of the set.
    const PolyLevelSet &constraints() const noexcept { return cons_; }

    /// The center c (n).
    const Tensor &c() const noexcept { return poly_.center(); }

    /// The dependent generators G (h, n), one per row.
    const Tensor &generators() const noexcept { return poly_.generators(); }

    /// The exponent matrix E of the dependent generators.
    const Exponents &exponents() const noexcept { return poly_.exponents(); }

    /// The independent generators GI (q, n), one per row.
    const Tensor &independent_generators() const noexcept { return poly_.independent_generators(); }

    /// The identifiers of the factors.
    const std::vector<int64_t> &ids() const noexcept { return poly_.ids(); }

    /// The matrix A of the constraints A x^R = b.
    const Tensor &A() const noexcept { return cons_.A(); }

    /// The offset b of the constraints A x^R = b.
    const Tensor &b() const noexcept { return cons_.b(); }

    /// The exponent matrix R of the constraint monomials.
    const Exponents &constraint_exponents() const noexcept { return cons_.exponents(); }

    /// The set without its constraint, a superset.
    PolyZonotope poly_zonotope() const { return poly_; }


    // Conversions ---------------------------------------------------------------------------------

    /// The set of a zonotope: its generators dependent on the identity exponents, no constraint.
    explicit ConPolyZono(const Zonotope &Z);

    /// The set of S.zonotope(), which holds the spectrahedral shadow.
    explicit ConPolyZono(const SpectraShadow &S);

    /// The set of a polynomial zonotope, without a constraint.
    explicit ConPolyZono(const PolyZonotope &poly);

    /// The set of a constrained zonotope: its rows A x = b on the identity monomials.
    explicit ConPolyZono(const ConZonotope &cz);

    /// The set of an ellipsoid: exact, generators on n factors and an extra one in the constraint.
    explicit ConPolyZono(const Ellipsoid &E);

    /// The set of a capsule: Capsule::con_poly_zono.
    explicit ConPolyZono(const Capsule &C);

    /// The set of a bounded polytope: Polytope::con_poly_zono.
    explicit ConPolyZono(const Polytope &P);

    /// The set of an interval: its zonotope with a generator per side, no constraint.
    explicit ConPolyZono(const Interval &I);

    /// The set of a list of Taylor models, one per coordinate, no constraint
    /// (Taylm::con_poly_zono).
    explicit ConPolyZono(const std::vector<Taylm> &T);

    /// A constrained zonotope that contains the set: the constraints as extra coordinates
    /// ("extend"), linearized with a remainder ("linearize") or both ("all", default), after
    /// rescale with the contraction ("linearize" default, or "none").
    ConZonotope con_zonotope(const std::string &method = "all",
                             const std::string &contraction = "linearize") const;

    /// An ellipsoid that contains the set: the shape of the interval enclosure in the principal
    /// axes, scaled by an upper bound of the quadratic form by the method (default "split").
    Ellipsoid ellipsoid(const std::string &method = "split") const;

    using ContSet::interval;
    /// The interval enclosure with the constraints (interval() ignores them): "conZonotope" by the
    /// enclosing one, "interval" on the factor domain that they leave, "split" by 2^8 pieces; empty
    /// if the set is proved empty.
    Interval interval(const std::string &method) const;

    /// A polytope that contains the set: that of con_zonotope(method, contraction).
    Polytope polytope(const std::string &method = "all",
                      const std::string &contraction = "linearize") const;

    /// A zonotope that contains the set: the factor domain cut by the constraints with the method,
    /// then the zonotope of the polynomial zonotope on it; "none" cuts nothing, "drop" keeps both
    /// blocks of generators side by side. Error::empty_set if the cut domain is empty.
    Zonotope zonotope(const std::string &method = "linearize") const;


    // Operations ----------------------------------------------------------------------------------

    /// The Cartesian product, each set on its own factors.
    ConPolyZono cart_prod(const ConPolyZono &S) const;

    /// The generators of equal exponents merged, then the monomials, then the factors no block
    /// reads dropped; tol is checked and unused.
    ConPolyZono compact(const std::optional<std::string> &method = std::nullopt,
                        Tol tol = std::nullopt) const;

    /// Whether the set S is proven to lie in this set, and whether the answer is certain; the one
    /// method is "approx".
    std::pair<bool, bool> contains_certified(const ContSet &S, const std::string &method = "approx",
                                             Tol tol = std::nullopt) const;

    /// A set that holds the convex hull: n + 1 weighted copies of the linear combination, the
    /// weights summing to one; the independent generators are made dependent first.
    ConPolyZono convex_hull(const ConPolyZono &S) const;

    /// The empty set of dimension n: the constraint 0 = 1.
    static ConPolyZono empty(int64_t n);

    /// A set that holds the segments between this set and S, which share factors, exponents and
    /// constraints; Error::wrong_value otherwise.
    ConPolyZono enclose(const ConPolyZono &S) const;

    /// The same with the second set M cPZ + Z (the zonotope Z).
    ConPolyZono enclose(const Tensor &M, const Zonotope &Z) const;

    /// The same with the second set M cPZ + I (the interval I).
    ConPolyZono enclose(const Tensor &M, const Interval &I) const;

    /// The sum over the same factors: both sets have the identifiers of this one and the same
    /// constraint; the generators join.
    ConPolyZono exact_plus(const ConPolyZono &S) const;

    /// A random constrained polynomial zonotope that is not empty; the counts default to random.
    static ConPolyZono generate_random(Rng &rng, std::optional<int64_t> dimension = std::nullopt,
                                       std::optional<int64_t> nr_generators = std::nullopt,
                                       std::optional<int64_t> nr_constraints = std::nullopt,
                                       std::optional<int64_t> nr_factors = std::nullopt,
                                       std::optional<int64_t> nr_ind_generators = std::nullopt);

    /// The set at the factor id restricted to val, a sub-interval of [-1, 1]: the factor becomes
    /// center + radius * a in the generators and in the rows.
    ConPolyZono get_subset(int64_t id, const Interval &val) const;

    /// The intersection: the independent generators become dependent, and the rows
    /// G1 a1 - G2 a2 = c2 - c1 pin the two points together.
    ConPolyZono intersect(const ConPolyZono &S) const;

    /// The independent generators as dependent ones on new factors.
    ConPolyZono dependent() const;

    /// Whether the constraints are shown to leave no point: the domain of the factors, halved
    /// `splits` times along its longest side, is contracted at most `iterations` times by a method
    /// of rescale until nothing is left. False says nothing.
    bool is_empty_by_contraction(const std::string &method = "linearize", int iterations = 1,
                                 int splits = 0) const;

    /// Whether the set may meet a polytope or an interval: false is certain, true says nothing.
    /// tol (default: 0) widens the equalities.
    bool is_intersecting(const Polytope &P, Tol tol = std::nullopt) const;
    /// The same against an interval.
    bool is_intersecting(const Interval &I, Tol tol = std::nullopt) const;

    /// The same against a zonotope, constrained zonotope, bundle, (constrained) polynomial
    /// zonotope or capsule, by a linear program; false is certain. Also polytope and interval.
    bool is_intersecting(const ContSet &S, Tol tol = std::nullopt) const;

    /// Whether the stored data agree within tol, field by field.
    bool isequal(const ConPolyZono &S, Tol tol = std::nullopt) const;

    /// The set in N dimensions with state i at position dims[i]: a permutation.
    ConPolyZono lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// The points (1 + t)/2 x + (1 - t)/2 y, x in this set, y in S, t in [-1, 1].
    ConPolyZono linear_combination(const ConPolyZono &S) const;

    /// M * cPZ for a matrix M (k, n): exact, the constraint stays.
    ConPolyZono linear_map(const Tensor &M) const;

    using ContSet::mink_diff;

    /// The Minkowski difference {x | x + S2 in this set}, enclosed: the set methods, and the
    /// shift by -p for a point.
    ConPolyZono mink_diff(const Tensor &p) const;

    /// The set {0} of n dimensions.
    static ConPolyZono origin(int64_t n);

    /// The Minkowski sum: with a constrained polynomial zonotope its factors and constraint join
    /// on blocks.
    ConPolyZono plus(const ConPolyZono &S) const;

    /// The sum with a zonotope, which joins the independent part.
    ConPolyZono plus(const Zonotope &Z) const;

    /// The set shifted by the point v.
    ConPolyZono plus(const Tensor &v) const;

    /// The image under z_i = x' Q[i] x: PolyZonotope::quad_map of the polynomial part, the
    /// constraints kept on their factors.
    ConPolyZono quad_map(const std::vector<Tensor> &Q) const;

    /// At most order * n generators: compact, then the generators of the two blocks ranked by
    /// ||g||_1 - ||g||_inf; the (order - 1) n first stay, the rest is a box.
    ConPolyZono reduce(int order = 1) const;

    /// A set with fewer constraints that contains this one: constraints are solved for a monomial
    /// and substituted into the states; exactly while one is possible (no number), or until nr_con
    /// remain.
    ConPolyZono reduce_constraints(const std::optional<int64_t> &nr_con = std::nullopt) const;

    /// Whether the set is a point (type "point": no generator in either block) or empty (type
    /// "emptySet": only the row 0 = 1 of no monomial is recognized); other types are not supported.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;

    /// The same set with every factor on its part of the domain that the contractor (default
    /// "forwardBackward") leaves; Error::empty_set if none is left.
    ConPolyZono rescale(const std::string &method = "forwardBackward") const;

    /// The halves of the interval I (default: interval()) along coordinate dim, each intersected
    /// with the set.
    std::pair<ConPolyZono, ConPolyZono>
    split(int64_t dim, const std::optional<Interval> &I = std::nullopt) const;

    /// The halves a in [-1, 0] and [0, 1] of the factor id.
    std::pair<ConPolyZono, ConPolyZono> split_dep_factor(int64_t id) const;

    /// The halves along the factor of the largest summed squared length; a set without factors
    /// twice.
    std::pair<ConPolyZono, ConPolyZono> split_longest_gen() const;

    /// The identifier of the factor that split_longest_gen halves; none for a set without factors.
    std::optional<int64_t> longest_gen_factor() const;

    using ContSet::support_function;
    /// The largest ("upper") or least ("lower") value of d'x over the set for directions d (...,
    /// n), bounded with the constraints by the method "conZonotope", "interval" or "split" (in
    /// `splits` halvings).
    Tensor support_function(const Tensor &d, const std::string &type, const std::string &method,
                            int splits = 8) const;

    using ContSet::support_function_range;
    /// The interval (..., 1) of both bounds by the method; empty if the set is proved empty.
    Interval support_function_range(const Tensor &d, const std::string &method,
                                    int splits = 8) const;

    /// A set that contains the union of this set and S, a constrained polynomial zonotope or a set
    /// that converts to one.
    ConPolyZono unite(const ConPolyZono &S) const;

    /// The union with a polynomial zonotope.
    ConPolyZono unite(const PolyZonotope &S) const;

    /// The union with a zonotope.
    ConPolyZono unite(const Zonotope &S) const;

    /// The union with a constrained zonotope.
    ConPolyZono unite(const ConZonotope &S) const;

    /// The union with an interval.
    ConPolyZono unite(const Interval &S) const;

  protected:
    // Implementation of ContSet -------------------------------------------------------------------

    // The ContSet interface
    int64_t dim_impl() const override { return c().shape()[0]; }
    Tensor center_impl() const override { return c(); }
    Set reduce_impl(int order) const override { return reduce(order); }
    Set translate_impl(const Tensor &v) const override { return plus(v); }
    Set linear_map_impl(const Tensor &M) const override { return linear_map(M); }
    Tensor support_function_impl(const Tensor &d) const override;
    // the enclosures, the random points and the plot (one file each)
    Interval interval_impl() const override;
    Tensor rand_point_impl(int64_t num_samples, Rng &rng) const override;
    Tensor rand_point_type_impl(int64_t num_samples, const std::string &type,
                                Rng &rng) const override;
    Set project_impl(const std::vector<int64_t> &dims) const override;
    Tensor vertices_impl() const override;
    Set mink_diff_impl(const ContSet &S2, const std::optional<std::string> &method) const override;
    /// The points proven to lie in the set; there is no exact method.
    Mask contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const override;
    bool representsa_impl(const std::string &type, Tol tol) const override {
        return representsa(type, tol);
    }
    Record record_impl() const override;
    // a constrained polynomial zonotope is compact
    bool is_bounded_impl() const override { return true; }
    bool is_full_dim_impl(Tol tol) const override;
    Set lift_impl(int64_t N, const std::vector<int64_t> &proj) const override;
    Set compact_impl(const std::optional<std::string> &method, Tol tol) const override {
        return compact(method, tol);
    }
    std::optional<std::vector<std::string>> compact_methods_impl() const override {
        return std::vector<std::string>{"all"};
    }
};

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
