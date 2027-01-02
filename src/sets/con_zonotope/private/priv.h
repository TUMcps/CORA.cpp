// priv - the private helpers of the constrained-zonotope operations
//
// Not for callers of the class: the operations of the class and the sets that convert to it use
// them. The linear programs of the class run on the host, on one (unbatched) set.
//
// Syntax:
//           ConZonotope Z = priv_compact(cz);
//           HostConZonotope H = priv_host_con_zonotope(cz);
//           bool empty = priv_is_empty(H);
//
// See also: con_zonotope.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   28-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/con_zonotope/methods.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

// Fourier-Motzkin ---------------------------------------------------------------------------------

/// The order of the sum of a row's other terms: `cora` takes the row's sum minus the term (fast),
/// `coralean` sums the other terms one by one (bit-exact with the oracle).
enum class FmOrder { cora, coralean };

/// The factor bounds (M, q) of {x in [bl, bu] | A x <= b} (A (M, p, q), b (M, p)) after at most
/// `passes` passes, which end when no bound moves by more than tighter (priv_fourier_motzkin.cpp).
std::pair<Tensor, Tensor> priv_fourier_motzkin(const Tensor &A, const Tensor &b, Tensor bl,
                                               Tensor bu, int64_t passes, FmOrder order,
                                               double tighter);


// Floats ------------------------------------------------------------------------------------------

/// The larger and the smaller of two floats; a NaN is kept (the sum of both when one is NaN).
inline double priv_float_max(double a, double b) { return a <= b ? b : (b < a ? a : a + b); }
inline double priv_float_min(double a, double b) { return a <= b ? a : (b < a ? b : a + b); }

/// The values of a (rows, cols) matrix on the host, row-major; none for zero rows.
inline std::vector<double> priv_host_rows(const Tensor &T) {
    return T.shape()[0] == 0 ? std::vector<double>{} : T.data();
}


// Columns -----------------------------------------------------------------------------------------

/// The constraint offset b (..., p) as a column (..., p, 1), on which the algorithms of the
/// class run (a view of the stored vector, the bits unchanged).
inline Tensor priv_b_column(const ConZonotope &cz) { return cz.b().expand_dims(-1); }


/// The positions first, ..., first + n - 1 of n factors that stand after `first` new ones
/// (the positions of Polytope::lift for the factor polytope of a set).
inline std::vector<int64_t> priv_positions(int64_t first, int64_t n) {
    std::vector<int64_t> positions(static_cast<std::size_t>(n));
    std::iota(positions.begin(), positions.end(), first);
    return positions;
}


// Pairs and compaction ---------------------------------------------------------------------------

/// Raises if a binary operation of two constrained zonotopes is refused: the sets must have
/// one batch shape and, if same_dim, one dimension.
void priv_check_pair(const ConZonotope &a, const ConZonotope &b, bool same_dim);

/// The rows of [A, b] that are not all zero, as host indices (of a batch, those that some member
/// keeps).
std::vector<int64_t> priv_nonzero_rows(const Tensor &A, const Tensor &b);

/// The rows and generator columns of cz that compaction of zeros keeps: the rows of [A, b]
/// that are not all zero and the columns of [G; A] that are not all zero (of a batch, those that
/// some member keeps), as host indices.
std::pair<std::vector<int64_t>, std::vector<int64_t>> priv_nonzero_parts(const ConZonotope &cz);

/// cz without the constraint rows 0 = 0 and the generators that are zero and in no constraint
/// (the compaction of zeros); only exact zeros count.
ConZonotope priv_compact(const ConZonotope &cz);

/// The set M cz + t (a matrix product and a shift by a point): the linear image of the
/// center and the generators, the constraints unchanged; t may be empty (no shift).
ConZonotope priv_affine_image(const ConZonotope &cz, const Tensor &M,
                              const std::optional<Tensor> &t);

/// The factor polytopes of two sets side by side, the factors of cz1 first: the
/// constraints on the block diagonal.
Polytope priv_factor_product(const ConZonotope &cz1, const ConZonotope &cz2);

/// The Minkowski sum of two constrained zonotopes: centers add, generators join, constraints on
/// the block diagonal.
ConZonotope priv_minkowski_sum(const ConZonotope &cz1, const ConZonotope &cz2);

/// The points x of cz1 whose image (Mc + MG x) is a point of cz2: the
/// factors of both stack and one equality per dimension makes them agree; Mc (..., n2) and MG
/// (..., m1, n2), one generator per row, are the center and generators of the image of cz1.
ConZonotope priv_agreement(const ConZonotope &cz1, const ConZonotope &cz2, const Tensor &Mc,
                           const Tensor &MG);


// Corners and vertices ----------------------------------------------------------------------------

/// Points of a single constrained zonotope that contain its vertices, as columns (n, K): none if
/// the set is empty. A convex set contains the set exactly if it contains these points.
Tensor priv_vertex_candidates(const ConZonotope &cz);


// Linear programs ---------------------------------------------------------------------------------

/// A single constrained zonotope on the host: c (n) and G (n x m), row-major, and the programs
/// of its factor polytope in the unit box, whose equalities are A (p x m) and b (p).
struct HostConZonotope {
    int64_t n = 0, m = 0, p = 0;
    std::vector<double> c, G;
    Polytope::LinearPrograms factors;

    const std::vector<double> &A() const noexcept { return factors.program().Aeq; }
    const std::vector<double> &b() const noexcept { return factors.program().beq; }
};

/// The values of a single (unbatched) constrained zonotope on the host.
HostConZonotope priv_host_con_zonotope(const ConZonotope &cz);

/// Whether exact factors prove the point p (n values) in H, up to a tolerance of rounding size.
bool priv_point_proved(const HostConZonotope &H, const std::vector<double> &p, double tol);

/// The solver's factors of the point p (n values); none if it finds none.
std::optional<std::vector<double>> priv_point_factors(const HostConZonotope &H,
                                                      const std::vector<double> &p);

/// Whether exact factors prove every point (N, n) at most kPointsProved from H, or that share of a
/// coordinate; for a bundle from the intersection of its members, H as the solver sees it.
bool priv_points_proved(const HostConZonotope &H, const Tensor &points);
bool priv_points_proved(const std::vector<Zonotope> &members, const HostConZonotope &H,
                        const Tensor &points);

/// Whether exact factors and directions prove an interior point of H, a set thicker than tol; for
/// a bundle of its members, H their intersection.
bool priv_interior_proved(const HostConZonotope &H, double tol);
bool priv_interior_proved(const std::vector<Zonotope> &members, const HostConZonotope &H,
                          double tol);

/// N points (N, n) of the uniform walk of that type from the point start of the set, not empty.
Tensor priv_walk_points(const ConZonotope &cz, const Tensor &start, const std::string &type,
                        int64_t N, Rng &rng);

/// Proved bounds of the least and the largest value of d'(c + G x) over the factors x with
/// |x|_inf <= 1 and A x = b, a program each, rounded once, outward (+-Inf where none is proved);
/// none if there is proved to be no such x.
std::optional<std::pair<double, double>> priv_range(const HostConZonotope &H,
                                                    const std::vector<double> &d);

/// A proved bound of the largest value of d'(c + G x) over the factors x with |x|_inf <= 1 and
/// A x = b, rounded once, outward (+Inf where none is proved), the point c + G x of the
/// maximizer and the factors x; none if there is proved to be no such x.
struct PrivSupport {
    double value;
    std::vector<double> point, factors;
};
std::optional<PrivSupport> priv_support(const HostConZonotope &H, const std::vector<double> &d);

/// A support value with the maximizer of its certificate (priv_maximizer), the point c + G x
/// summed in doubles and the factors x; neither is certified.
PrivSupport priv_with_maximizer(const HostConZonotope &H, double value, LinProgResult best);

/// Whether no x has |x|_inf <= 1 and A x = b.
bool priv_is_empty(const HostConZonotope &H);

/// The least and the largest value of every factor over the nonempty polytope (2 m programs).
std::pair<std::vector<double>, std::vector<double>> priv_factor_ranges(const HostConZonotope &H);


// The passes of Fourier and Motzkin ---------------------------------------------------------------

/// The rows a x <= r on the h factors, row-major.
struct FactorRows {
    int64_t h = 0;
    std::vector<double> a, r;
    std::size_t count() const { return r.size(); }
};

/// The ranges [lo, hi] of the factors.
struct FactorBox {
    std::vector<double> lo, hi;
};

/// The ranges in [-1, 1] that the rows leave each factor after `passes` passes; a factor with
/// lo > hi proves that no point satisfies the rows.
FactorBox priv_contract_factors(const FactorRows &rows, int passes);

/// Makes every row C_i x <= d_i (C row-major, h columns) whose offset or coefficients are no
/// finite numbers, as after an overflow in cut, the row 0 x <= 0: it then bounds nothing.
void priv_free_rows(std::vector<double> &C, std::vector<double> &d, int64_t h);


// Checks ------------------------------------------------------------------------------------------

/// Raises Error::dimension_mismatch unless the polytope P has the dimension of Z, and
/// Error::not_supported (`single` is the rest of the message) if the center c is a batch.
void priv_check_polytope(const ConZonotope &Z, const Polytope &P, const Tensor &c,
                         const char *single);

/// ConZonotope::contains by the exact test, after its checks (contains.cpp).
Mask priv_contains_by(const ConZonotope &cz, const methods::ConZonotopeOperand &S, double tol);

/// Upper bounds (B, n, 1) of g'x over {|x|_inf <= 1, A x <= b} for the rows g of G (B, n, q) by
/// the dual variables (priv_dual_bounds.cpp).
Tensor priv_dual_support(const Tensor &A, const Tensor &b, const Tensor &G, int max_iter,
                         double step);

/// ConZonotope::contains of "exact:polymax": against the halfspaces of the set.
Mask priv_contains_polymax(const ConZonotope &cz, const methods::ConZonotopeOperand &S, double tol);

/// ConZonotope::contains of "sampling:primal" and "sampling:dual", with a fresh Rng.
Mask priv_contains_sampled(const ConZonotope &cz, const methods::ConZonotopeOperand &S,
                           const std::string &method, double tol);

/// Whether `inner` lies in `outer`, both with a point: true if the linear program of Sadraddini and
/// Tedrake on their AH-polytopes finds slacks of at most tol; sufficient, not necessary.
bool priv_containment_ah(const ConZonotope &outer, const ConZonotope &inner, double tol);

/// ConZonotope::contains of a set by "approx" (contains.cpp).
Mask priv_contains_approx(const ConZonotope &cz, const methods::ConZonotopeOperand &S, double tol);

/// ConZonotope::zonotope of a set with constraints and points, by the null space or the reduction.
Zonotope priv_zonotope_by(const ConZonotope &cz, bool null_space);

/// ConZonotope::mink_diff of a zonotope by the method of the library.
ConZonotope priv_difference_by(const ConZonotope &cz, const Zonotope &S, const std::string &method);

/// ConZonotope::intersect_strip by the method of the library.
ConZonotope priv_strip_by(const ConZonotope &cz, const Tensor &C, const Tensor &phi,
                          const Tensor &y, const std::string &method);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
