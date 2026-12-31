// cont_set - the abstract set: what every set class offers
//
// Every set class derives from it; code that needs only what it offers (a specification, a
// plot, a simulation) takes any set. An operation has a public, non-virtual entry point here
// that checks its input once (InputChecks, an aux_check_inputs helper) and calls the class's
// protected `<operation>_impl`, which checks nothing: support_function and
// support_function_impl. Sets are immutable values: an operation returns a new set. They run on
// every Tensor backend and batch wherever the backend does; a point is (..., n), N points are
// (..., N, n) (#163). A class that does not implement an operation raises Error::noops. A
// conversion into a class (zonotope, polytope, ...) is the constructor of that class from a set
// (Zonotope(P)), the sets that make a set (empty, origin, inf) are static factories
// (Polytope::empty(n)), and enclose_points, quad_map and cubic_map are the static or member
// functions of the classes that have them (Zonotope::enclose_points, Z.quad_map, Z.cubic_map).
//
// See also: sets/set.h, sets/registry.h, sets/zonotope/zonotope.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@contSet/contSet.m
// CORA: contSet/@contSet/dim.m
// CORA: contSet/@contSet/lift.m
// CORA: contSet/@contSet/lift_.m
// CORA: contSet/@contSet/norm.m
// CORA: contSet/@contSet/norm_.m
// CORA: contSet/@contSet/enclose.m
// CORA: contSet/@contSet/volume.m
// CORA: contSet/@contSet/volume_.m
// CORA: contSet/@contSet/representsa_.m
// CORA: contSet/@contSet/boundaryPoint.m
// CORA: contSet/@contSet/randPoint_.m
// CORA: contSet/@contSet/vertices_.m
// CORA: contSet/@contSet/capsule.m
// CORA: contSet/@contSet/conPolyZono.m
// CORA: contSet/@contSet/conZonotope.m
// CORA: contSet/@contSet/ellipsoid.m
// CORA: contSet/@contSet/polyZonotope.m
// CORA: contSet/@contSet/polygon.m
// CORA: contSet/@contSet/polytope.m
// CORA: contSet/@contSet/zonoBundle.m
// CORA: contSet/@contSet/zonotope.m
// CORA: contSet/@contSet/empty.m
// CORA: contSet/@contSet/origin.m
// CORA: contSet/@contSet/Inf.m
// CORA: contSet/@contSet/enclosePoints.m
// CORA: contSet/@contSet/quadMap.m
// CORA: contSet/@contSet/cubMap.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/empty_mask.h"
#include "cora/sets/mask.h"

#include <array>
#include <concepts>
#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <source_location>
#include <string>
#include <utility>
#include <vector>

namespace cora {
class Rng;
} // namespace cora

namespace cora::sets {

class Interval;
class Set;


// Classes -----------------------------------------------------------------------------------------

/// The set classes, in the order of precedence (the lowest first); the binary registry is indexed
/// by them. Not every class is implemented yet.
enum class ClassId : unsigned char {
    /// The empty set.
    empty_set,
    /// The whole space.
    fullspace,
    /// A polygon.
    polygon,
    /// A level set.
    level_set,
    /// A constrained polynomial zonotope.
    con_poly_zono,
    /// A spectrahedral shadow.
    spectra_shadow,
    /// An ellipsoid.
    ellipsoid,
    /// A capsule.
    capsule,
    /// A polynomial zonotope.
    poly_zonotope,
    /// A polytope.
    polytope,
    /// A constrained zonotope.
    con_zonotope,
    /// A zonotope bundle.
    zono_bundle,
    /// A zonotope.
    zonotope,
    /// An interval.
    interval,
    custom, ///< a class defined outside the library (a Python subclass of ContSet)
    /// The number of classes; not a class.
    count,
};

/// The name of the class (C++ and Python, e.g. "Zonotope").
constexpr const char *class_name(ClassId id) noexcept {
    constexpr const char *names[] = {"EmptySet",     "Fullspace",     "Polygon",     "LevelSet",
                                     "ConPolyZono",  "SpectraShadow", "Ellipsoid",   "Capsule",
                                     "PolyZonotope", "Polytope",      "ConZonotope", "ZonoBundle",
                                     "Zonotope",     "Interval",      "ContSet"};
    return names[static_cast<int>(id)];
}

/// The precedence of the class: of two operands, the one of lower precedence implements the
/// operation.
constexpr int precedence(ClassId id) noexcept {
    constexpr int values[] = {0, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 1000};
    return values[static_cast<int>(id)];
}


// Results -----------------------------------------------------------------------------------------

/// The point where a linear function d'x is largest (or least) over a set (support_vector).
struct SupportVector {
    /// The value d'x (...), the one of support_function.
    Tensor value;
    /// The point (..., n); NaN for an empty member, infinite where no point attains the value.
    Tensor x;
    /// The factors of the generators (..., m) that give x, for a Zonotope and a ConZonotope.
    std::optional<Tensor> factors;
};


// The Abstract Set --------------------------------------------------------------------------------

/// The abstract set: what every set class offers.
class ContSet {
  public:
    /// Deletes a set through a pointer to the abstract class.
    virtual ~ContSet() = default;

    /// The class of the set, as an id.
    ClassId class_id() const noexcept { return id_; }

    /// The name of the class: "Zonotope", ..., or the name a custom class gives itself.
    std::string class_name() const {
        return id_ == ClassId::custom ? custom_class_name() : cora::sets::class_name(id_);
    }

    /// The dimension n.
    int64_t dim() const { return dim_impl(); }

    /// Which members of the batch are the empty set (#163): Interval, Ellipsoid and Polytope keep
    /// this mask; the other classes have none yet and encode the empty set in their data.
    const EmptyMask &empty_mask() const noexcept { return empty_; }

    /// The shape of the tensors that the elements stand for, such as (3, H, W) for images; () for a
    /// set of vectors. Every operation computes on the vectors of the entries in C order.
    Shape tensor_shape() const;

    /// Whether tensor_shape() is one: a check that costs nothing, for the operations on vectors.
    bool tensor_elements() const noexcept { return shape_ != nullptr; }

    /// Points or generators x (..., n) with the axes of the elements, (..., elem...).
    Tensor shaped(const Tensor &x) const;

    /// The inverse of shaped: x (..., elem...) as (..., n); a tensor of another shape as it is.
    Tensor flattened(const Tensor &x) const;

    /// An operand p of the entries as (..., n): p of the shape of the elements, or one that
    /// broadcasts to it as in NumPy, such as (3, 1, 1) with one number per channel; a vector (...,
    /// n) and one number as they are.
    Tensor broadcast_operand(const Tensor &p) const;

    /// Gives the elements the shape of n entries; () or (n) for vectors. Of two axes (r, c) a
    /// Zonotope and an Interval hold matrices (Zonotope::matrix), and another shape returns a
    /// matrix set to vectors; () keeps what the set holds.
    void set_tensor_shape(const Shape &shape);

    /// Gives the elements the shape of those of the set `like`, if it has one of n entries.
    void share_tensor_shape(const ContSet &like) {
        if (like.shape_) {
            share_shape_of(like);
        }
    }

    /// The center (..., n); NaN for an empty member.
    Tensor center() const;

    /// max_{x in S} d'x for a direction d (..., n); returns (...).
    /// type "lower" is the least value, min_{x in S} d'x.
    Tensor support_function(const Tensor &d, const std::string &type = "upper") const;

    /// The range of d'x over the set for a direction d (..., n): the interval (..., 1) from the
    /// lower to the upper value, empty for the empty set.
    Interval support_function_range(const Tensor &d) const;

    /// The point where d'x is largest over the set for a direction d (..., n), with the value and,
    /// for a zonotope, the factors of its generators; type "lower": where it is least. NaN for an
    /// empty member; Error::noops for a class whose support function is an upper bound.
    SupportVector support_vector(const Tensor &d, const std::string &type = "upper") const;

    /// The interval enclosure of the set, the tightest one where the class can compute it.
    Interval interval() const;

    /// num_samples random points of the set as rows (..., num_samples, n), drawn on the host with
    /// rng; the points of a fresh Rng(kSeed) without it, the same at each call.
    Tensor rand_point(int64_t num_samples, Rng &rng) const;
    /// One point, or num_samples of them, from a fresh Rng(kSeed).
    Tensor rand_point(int64_t num_samples = 1) const;
    /// num_samples points of the type "standard" (default), "extreme" (points of the boundary: the
    /// vertices of an interval or a polygon first, the maximizers of random directions) or a walk
    /// of the class; Error::not_supported for a type that the class does not have.
    Tensor rand_point(int64_t num_samples, const std::string &type, Rng &rng) const;
    /// The same from a fresh Rng(kSeed).
    Tensor rand_point(int64_t num_samples, const std::string &type) const;
    /// Normal draws inside a single Interval, Zonotope, Ellipsoid or Polytope (num_samples, n),
    /// each with this probability in the ellipsoid around the set; those outside the set are drawn
    /// again. The type "gaussian" of rand_point has the probability 0.7.
    Tensor rand_point_gaussian(int64_t num_samples, double probability, Rng &rng) const;
    /// The same from a fresh Rng(kSeed).
    Tensor rand_point_gaussian(int64_t num_samples, double probability = 0.7) const;
    /// All extreme points as rows (p, n), for num_samples = "all" and the type "extreme", of a
    /// class with finitely many: the vertices; for a polynomial zonotope the images of the corners
    /// of the factor box, which need not be vertices.
    Tensor rand_point(const std::string &num_samples, const std::string &type = "extreme") const;

    /// The projection onto the dimensions `dims` (0-based), in that order.
    Set project(const std::vector<int64_t> &dims) const;

    /// The vertices (batch..., p, n): exact if polytopic, else their hull contains the set; in the
    /// plane an ordered outline, counter-clockwise, non-convex for a non-convex set.
    Tensor vertices() const;

    /// The volume (...) of the set, a number per member: 0 for the empty set, Inf for an unbounded
    /// set of full dimension. method ("exact", "reduce" or "alamo") and the order >= 1 of "reduce"
    /// are used by the classes that have them; Error::noops for a class without a volume.
    Tensor volume(const std::string &method = "exact", int order = 5) const;

    /// Whether the set is, up to tol, a set of the kind `type` ("emptySet", "origin", "point",
    /// "interval", "zonotope", "polytope", ...: those the class knows); Error::noops for a class
    /// without it.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;
    /// The set as a set of the kind `type`, if representsa(type, tol) holds, else none. The origin
    /// and a point are the interval [p, p], a parallelotope is a Zonotope, a halfspace and a
    /// (constrained) hyperplane a Polytope; Error::not_supported if no conversion exists.
    std::optional<Set> representsa_as(const std::string &type, Tol tol = std::nullopt) const;

    /// The point where the ray from `start` in the direction dir leaves the set (the start
    /// defaults to the center; it must lie in the set). dir is a nonzero vector (n); the empty set
    /// gives no point (n, 0). Error::noops for a class without it.
    Tensor boundary_point(const Tensor &dir,
                          const std::optional<Tensor> &start = std::nullopt) const;

    /// The block of the set as text: its class, a summary and its fields, what `std::cout << S`
    /// prints (display.h).
    std::string display() const;

    /// The fields of the set: what display, to_json and print show (display.h).
    Record record() const { return record_impl(); }


    // Queries and maps ----------------------------------------------------------------------------

    /// Whether each point of p (..., N, n), or the one point (n), is in the set up to the distance
    /// tol: a Mask of a flag per point, (..., N), 0-d for one point. method names a variant of the
    /// class ("exact" or "approx" at least); S.contains(p).all() asks for all points.
    Mask contains(const Tensor &p, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the set is bounded; for a batch, whether every member is.
    bool is_bounded() const;

    /// Whether the set has a nonempty interior (is not in a lower-dimensional subspace). tol
    /// relaxes the rank or width test; default: the repository tolerance (docs/architecture.md).
    bool is_full_dim(Tol tol = std::nullopt) const;

    /// A set of at most `order` times the dimension generators that encloses the set (Girard's
    /// method); order >= 1.
    Set reduce(int order = 1) const;

    /// The image M S under the matrix M (..., m, n), in the class of the set.
    Set linear_map(const Tensor &M) const;

    /// The set scaled about its center by factor, a number or a vector (..., n): the center
    /// is subtracted, the set scaled coordinate by coordinate and the center added back.
    Set enlarge(const Tensor &factor) const;

    /// The set scaled about its center by one number for every coordinate.
    Set enlarge(double factor) const;

    /// The set shifted by -p for a point p (..., n), and for the static form -S + p; the Minkowski
    /// difference is mink_diff.
    Set minus(const Tensor &p) const;

    /// The set -S + p for a point p.
    static Set minus(const Tensor &p, const ContSet &S);

    /// -S = -1 * S, in the class of S.
    Set uminus() const;

    /// S itself.
    Set uplus() const;

    /// The set scaled coordinate by coordinate, diag(factor) * S:
    /// factor is a number or a vector (..., n).
    Set times(const Tensor &factor) const;

    /// The set scaled coordinate by coordinate by one number.
    Set times(double factor) const;

    /// The set without redundancy: method names a variant of the class, tol
    /// relaxes "is zero" and "is parallel". Error::noops for a class without it.
    Set compact(const std::optional<std::string> &method = std::nullopt,
                Tol tol = std::nullopt) const;

    /// The Minkowski difference {x | x + S2 in this set}; the method picks the
    /// algorithm of the class (default: the class's own), Error::noops for a pair without one.
    Set mink_diff(const ContSet &S2, const std::optional<std::string> &method = std::nullopt) const;

    /// The projections onto the blocks of coordinates [first, last] (0-based, both inclusive),
    /// one set per block.
    std::vector<Set> decompose(const std::vector<std::array<int64_t, 2>> &blocks) const;

    /// The set in N dimensions with coordinate proj[j] (0-based) the j-th coordinate of this set
    /// and 0 elsewhere: I(:, proj) * S.
    Set project_high_dim(int64_t N, const std::vector<int64_t> &proj) const;

    /// The orthogonal projection onto the hyperplane {x | c'x = d} for a normal c (..., n) of
    /// any length and an offset d, a number (...): (I - c c') S + d c with c normalized.
    Set project_on_hyperplane(const Tensor &c, const Tensor &d) const;

    /// The set in N >= n dimensions with its coordinate j at position proj[j] (0-based, default
    /// 0..n-1). A class defines what the other coordinates are: unbounded for an
    /// interval, absent for a zonotope, which therefore needs N = n and a permutation.
    Set lift(int64_t N, const std::optional<std::vector<int64_t>> &proj = std::nullopt) const;

    /// An upper bound (...) of the norm of the points: type one, two, inf or
    /// fro; method "ub" (default), "exact" or "ub_convex", of which a class offers what its norm_
    /// has. The empty set has norm -Inf.
    Tensor norm(Tensor::Norm type = Tensor::Norm::two, const std::string &method = "ub") const;

    /// A set that encloses this one and S2: the class of this set, which takes
    /// the operand it can (an interval and an interval, a zonotope and a zonotope); Error::noops
    /// otherwise.
    Set enclose(const ContSet &S2) const;

    /// A random set of one of the admissible classes ("interval", "zonotope"), of
    /// dimension n (default: uniform in 1..10), drawn with rng.
    static Set generate_random(Rng &rng, std::optional<int64_t> dimension = std::nullopt,
                               const std::vector<std::string> &admissible = {"interval",
                                                                             "zonotope"});

  protected:
    explicit ContSet(ClassId id) noexcept : id_(id) {}
    ContSet(ClassId id, EmptyMask empty) noexcept : empty_(std::move(empty)), id_(id) {}
    ContSet(const ContSet &) = default;
    ContSet(ContSet &&) noexcept = default;
    ContSet &operator=(const ContSet &) = default;
    ContSet &operator=(ContSet &&) noexcept = default;

    /// The name of a class defined outside the library (ClassId::custom).
    virtual std::string custom_class_name() const { return "ContSet"; }

    // The unchecked implementations: the inputs are valid.
    virtual int64_t dim_impl() const = 0;
    virtual Tensor center_impl() const = 0;
    virtual Tensor support_function_impl(const Tensor &d) const = 0;
    /// The support vector of the largest value; noops for a class without it. The caller replaces
    /// the point of a member with the value -Inf by NaN.
    virtual SupportVector support_vector_impl(const Tensor &d) const;
    virtual Interval interval_impl() const = 0;
    virtual Tensor rand_point_impl(int64_t num_samples, Rng &rng) const = 0;
    /// The points of a type other than "standard"; not_supported for a class without the type.
    virtual Tensor rand_point_type_impl(int64_t num_samples, const std::string &type,
                                        Rng &rng) const;
    /// All extreme points; not_supported for a class that has infinitely many.
    virtual Tensor rand_point_all_impl() const;
    virtual Set project_impl(const std::vector<int64_t> &dims) const = 0;
    virtual Tensor vertices_impl() const = 0;
    /// The class, the summary and the fields of the set.
    virtual Record record_impl() const = 0;

    // The unchecked forms that a class may implement; the others raise Error::noops.
    /// The flags of contains (the points are (..., n), the tolerance is valid); noops for a class
    /// without point containment.
    virtual Mask contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const;
    /// The volume v of a set that has one number, as a tensor: what volume_impl returns for it.
    static Tensor volume_number_impl(double v);
    /// The volume (the method and the order are valid); noops for a class without it.
    virtual Tensor volume_impl(const std::string &method, int order) const;
    /// representsa (the type is any string, the tolerance valid); noops for a class without it.
    virtual bool representsa_impl(const std::string &type, Tol tol) const;
    /// The boundary point (dir is nonzero and start lies in the set); noops for a class without it.
    virtual Tensor boundary_point_impl(const Tensor &dir, const Tensor &start) const;
    virtual bool is_bounded_impl() const;
    virtual bool is_full_dim_impl(Tol tol) const;
    virtual Set reduce_impl(int order) const;
    virtual Set linear_map_impl(const Tensor &M) const;
    /// The set translated by v (..., n): the plus of a set and a vector.
    virtual Set translate_impl(const Tensor &v) const;
    /// -1 * S, which a class with its own negation overrides.
    virtual Set uminus_impl() const;
    /// S translated by -0, which leaves every number as it is.
    virtual Set uplus_impl() const;
    /// diag(factor) * S for factor (..., n), which a class with its own product overrides.
    virtual Set times_impl(const Tensor &factor) const;
    /// The methods of the class's compact, which the entry checks together with tol; none: the
    /// class returns itself whatever the arguments (they are not read).
    virtual std::optional<std::vector<std::string>> compact_methods_impl() const;
    /// The compact of the class, with the method and tolerance as given by the caller.
    virtual Set compact_impl(const std::optional<std::string> &method, Tol tol) const;
    /// The generic enlarge formula, which a class with a cheaper one overrides.
    virtual Set enlarge_impl(const Tensor &factor) const;
    virtual Set mink_diff_impl(const ContSet &S2, const std::optional<std::string> &method) const;
    /// I(:, proj) * S, which a class with a cheaper one overrides.
    virtual Set project_high_dim_impl(int64_t N, const std::vector<int64_t> &proj) const;
    /// The lift (proj has one valid position per coordinate); noops for a class without it.
    virtual Set lift_impl(int64_t N, const std::vector<int64_t> &proj) const;
    /// The norm (type and method are valid); noops for a class without it.
    virtual Tensor norm_impl(Tensor::Norm type, const std::string &method) const;
    /// The enclosure of two sets; noops for a class that cannot take the class of S2.
    virtual Set enclose_impl(const ContSet &S2) const;

    /// The shape of the elements for display: " (3 x 32 x 32)"; "" for vectors.
    std::string shape_note() const;

    /// The shape that the elements of both sets broadcast to, as in NumPy; none if no set has to be
    /// broadcast: equal shapes, or a set of vectors. Error::dimension_mismatch if there is none.
    std::optional<Shape> broadcast_shape(const ContSet &S) const {
        return shape_ && S.shape_ ? broadcast_shapes_of(S) : std::nullopt;
    }

    /// broadcast_shape of two sets of tensors.
    std::optional<Shape> broadcast_shapes_of(const ContSet &S) const;

    /// share_tensor_shape of a set of tensors.
    void share_shape_of(const ContSet &like);

    /// Points or generators x (..., n) of the set broadcast to elements of the shape `full`, as
    /// vectors of the entries.
    Tensor broadcast_elements(const Tensor &x, const Shape &full) const;

    /// The map M (k, n) of all entries: that of linear_map_impl, on the set of vectors if the
    /// elements are tensors, whose linear_map would multiply the elements.
    Set map_of_entries(const Tensor &M) const;

    /// The set as one of vectors, without the shape of the elements; noops for a class that does
    /// not override it.
    virtual Set vectors_impl() const;

    /// The entries of an element: dim(), and r c of an interval of matrices.
    virtual int64_t entries_impl() const { return dim_impl(); }

    /// Stores the elements as the shape asks for, in C order, in a class with matrix sets; whether
    /// it holds matrices of this shape now. The others do nothing.
    virtual bool matrix_storage_impl(const Shape &) { return false; }

    /// The empty members (see empty_mask), set by the class's constructor.
    EmptyMask empty_;

  private:
    ClassId id_;
    /// The shape of the elements; null for vectors.
    std::shared_ptr<const Shape> shape_;
};

/// The set S with elements of the shape, such as (3, H, W); () for vectors.
template <std::derived_from<ContSet> S>
S with_tensor_shape(S set, const Shape &shape) {
    set.set_tensor_shape(shape);
    return set;
}

/// The set S with the element shape of the set `like`.
template <std::derived_from<ContSet> S>
S with_shape_of(S set, const ContSet &like) {
    set.share_tensor_shape(like);
    return set;
}

/// Prints the block of the set (its JSON object with OutputFormat::json).
inline std::ostream &operator<<(std::ostream &out, const ContSet &S) {
    write_display(out, S.record());
    return out;
}

/// Whether two sets of the class S intersect in a set of the class S (S::intersect(S) returns an
/// S): the classes whose intersection stays in the class, as the registry computes it.
template <class S>
concept ClosedUnderIntersect = std::derived_from<S, ContSet> && requires(const S &A, const S &B) {
    { A.intersect(B) } -> std::same_as<S>;
};

/// The intersection of two sets of one class, in that class (Interval & Interval is an Interval,
/// Polytope & Polytope a Polytope); the same set as the type-erased Set & Set.
template <ClosedUnderIntersect S>
S operator&(const S &A, const S &B) {
    return A.intersect(B);
}

namespace detail {

/// The refusal of project_high_dim(N, proj) for a set of dimension n; the entries of every set
/// class that has the operation raise it (lift has the same checks).
void check_project_high_dim(int64_t n, int64_t N, const std::vector<int64_t> &proj);

/// The refusal of a conversion that is not ported, as an expression of the target class T, so
/// that a delegating constructor can raise it: it never returns; the message names the caller.
template <class T>
[[noreturn]] T
refuse_conversion(const std::string &message,
                  const std::source_location &where = std::source_location::current()) {
    CORA_FAIL_AT(Error::not_supported, message, where);
}

/// Refuses a method of contains or is_intersecting other than "exact" and "approx" (a
/// class with one algorithm answers both alike).
inline void check_predicate_method(const std::string &method) {
    if (method != "exact" && method != "approx") {
        CORA_FAIL(Error::wrong_value,
                  std::string("the method must be 'exact' or 'approx', got '") + method + "'");
    }
}


// Details -----------------------------------------------------------------------------------------

/// The lift of a set that cannot grow is a permutation: the state of position j of the lifted set
/// is state source[j]; lift_plan raises what refuses the call, checks on or off.
struct LiftPlan {
    /// The source coordinate of each coordinate of the lifted set.
    std::vector<int64_t> source;
};

/// The plan of the lift of a set of dimension n to N, for the coordinates dims.
LiftPlan lift_plan(int64_t n, int64_t N, const std::vector<int64_t> &dims);

/// The positions of the coordinates of a lift of a set of dimension n: the given ones, else 0..n-1.
std::vector<int64_t> lift_positions(int64_t n, const std::optional<std::vector<int64_t>> &proj);

} // namespace detail

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
