// tolerance - the one tolerance policy: what a `tol` argument means when it is left out
//
// A `tol` of contains and is_intersecting is a distance in the units of the set: a point is in S up
// to tol if a point of S is at most tol away. With nothing set, tol is default_tol, no tolerance of
// a user but the rounding allowance, a share of the size of the numbers (rounding_share). Numbers
// compared with a `tol` (isequal, representsa) agree absolutely or relatively (within_tol).
//
// Every `tol` of the public API defaults to unset. An unset tol is resolved at the entry point,
// in this order: the explicit argument, the innermost ToleranceScope of the thread, the process
// default (set_default_tolerance), default_tol(dtype). No function has a number of its own.
//
// Syntax:
//           double t = resolve_tol(tol, dtype);
//           ToleranceScope loose(1e-10);
//           set_default_tolerance(1e-10);
//           set_default_tolerance(std::nullopt);
//           double share = rounding_share(t);
//           double d = distance_beyond_rounding(t);
//           double r = outside_reach(t, size);
//
// Inputs:
//           tol - an explicit tolerance or std::nullopt
//           dtype - the dtype of the data compared
//           size - the magnitude of a coordinate, a number or a tensor
//
// Outputs:
//           t - the tolerance to compare with
//           share - the rounding forgiven on top of the distance t, relative to the numbers
//           d - t, or 0 if t asks for no more than rounding
//           r - how far outside a set that coordinate may lie
//
// See also: global/within_tol.h, global/settings.h (the same scoping), docs/architecture.md

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   26-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA has a default per function; CORA.cpp has one policy

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>

#include "cora/global/tensor/tensor.h"

namespace cora {

// NOLINTBEGIN(tolerance): this header defines the repository tolerances and thresholds

/// A tolerance argument: a nonnegative number, or unset (resolve_tol picks it).
using Tol = std::optional<double>;

/// The smallest x with 1 + x != 1 in dtype (MATLAB's eps).
inline double machine_eps(DType dtype) noexcept {
    return dtype == DType::float32 ? double(std::numeric_limits<float>::epsilon())
                                   : std::numeric_limits<double>::epsilon();
}

/// The least positive normal number of dtype: a floor of a denominator that keeps 1 / x finite
/// in that dtype (kTiny is 0 in float32, and a width below this squared or inverted overflows).
inline double least_normal(DType dtype) noexcept {
    return dtype == DType::float32 ? double(std::numeric_limits<float>::min())
                                   : std::numeric_limits<double>::min();
}

/// The machine epsilon of double, for scalar code.
inline double machine_eps() noexcept { return machine_eps(DType::float64); }

/// 100 machine epsilons of dtype: the default tolerance of contains, which absorbs the rounding
/// of the few operations between a set and its scaled copy (contains(Z, 1.0*Z) holds); float32
/// gets the same multiple of its own, larger epsilon.
inline double default_tol(DType dtype) noexcept { return 100 * machine_eps(dtype); }

/// The rounding that a comparison at tol forgives besides the distance tol, as a share of the size
/// of the numbers compared: tol if that is a default (tol = 0 forgives nothing), else the default
/// of double.
inline double rounding_share(double tol) noexcept {
    return tol == default_tol(DType::float32) ? tol : std::min(tol, default_tol(DType::float64));
}

/// tol if it is a distance beyond rounding, else 0: where only an explicit tolerance widens a set.
inline double distance_beyond_rounding(double tol) noexcept {
    return tol > rounding_share(tol) ? tol : 0.0;
}

/// How far outside a set a coordinate of the magnitude `size` may lie at the distance tol: tol, or
/// the rounding rounding_share(tol) * size where that is more. contains and is_intersecting of
/// every set take the allowed distance from here.
inline double outside_reach(double tol, double size) noexcept {
    return std::fmax(tol, rounding_share(tol) * size);
}

/// A default tol, meant for numbers of the size 1 as an absolute distance, for a set of the
/// magnitude `size`: below 2^-20 it shrinks with the set, so that it does not swallow it.
inline double tol_of_size(double tol, double size) noexcept {
    return size > 0 && size < 0x1p-20 ? tol * size * 0x1p20 : tol;
}

/// outside_reach of every entry of `size`, the magnitudes of coordinates.
inline Tensor outside_reach(double tol, const Tensor &size) {
    return (size * rounding_share(tol)).maximum(size.full_like(size.shape(), tol));
}

/// The tolerance on this thread without an argument: its innermost ToleranceScope, else the
/// process default; empty if both are unset.
Tol current_tolerance() noexcept;

/// The process default for threads without a ToleranceScope; std::nullopt restores default_tol.
void set_default_tolerance(Tol tol) noexcept;

/// `tol` if set, else current_tolerance(), else default_tol(dtype).
double resolve_tol(Tol tol, DType dtype) noexcept;

/// `tol` as resolved from `given`, and for a default one tol_of_size of the largest entry of the
/// data of a set.
inline double tol_of_data(double tol, const Tol &given, std::initializer_list<Tensor> data) {
    if (given || current_tolerance()) {
        return tol;
    }
    double size = 0.0;
    for (const Tensor &t : data) {
        size = t.numel() > 0 ? std::max(size, t.detach().abs().max().item()) : size;
    }
    return tol_of_size(tol, size);
}

/// Raises Error::wrong_value, "<operation>: tol must be nonnegative, got <tol>", if the tolerance
/// that resolve_tol gives for the dtype (float64 without one) is negative or NaN.
void check_tol(Tol tol, DType dtype);

/// check_tol for a tolerance of numbers (float64).
void check_tol(Tol tol);

/// resolve_tol for numbers, which are doubles.
inline double resolve_tol(Tol tol) noexcept { return resolve_tol(tol, DType::float64); }

/// Sets the tolerance of every operation on this thread that is given none, until the scope ends.
class ToleranceScope {
  public:
    /// Sets the default tolerance for the scope.
    explicit ToleranceScope(double tol) noexcept;

    /// Restores the default tolerance that was set before.
    ~ToleranceScope();

    /// A scope cannot be copied.
    ToleranceScope(const ToleranceScope &) = delete;

    /// A scope cannot be assigned.
    ToleranceScope &operator=(const ToleranceScope &) = delete;

  private:
    Tol previous_;
};

/// The thresholds of the numerical methods: fixed numbers of an algorithm (a rounding slack, a
/// pivot size, a picture resolution), not tolerances that a user relaxes. Numeric literals of
/// this kind live here, each with its meaning; library code has none of its own.
namespace numerics {
// Containment -------------------------------------------------------------------------------------

/// contains by sampling or "opt": a point counts as outside only beyond this share of the size.
inline constexpr double kSearchMargin = 1e-9;
/// reduce "constOpt": the least relative gain of the volume that goes on.
inline constexpr double kVolumeGain = 1e-6;


// Ellipsoids --------------------------------------------------------------------------------------

/// mink_diff: shape matrices whose difference is at most this share of them are nearly equal.
inline constexpr double kNearShapes = 1e-6;
/// mink_diff: a difference of a squared size up to this is read as a point by the intersection.
inline constexpr double kPointShape = 1e-12;
/// mink_diff: a subtrahend whose eigenvalues span more than this has no relative eigenvalues.
inline constexpr double kIllConditioned = 1e-10;
/// mink_diff: eigenvalues up to this share of the largest one are outside the range.
inline constexpr double kRangeEigenvalue = 1e-12;


// Time and steps ----------------------------------------------------------------------------------

inline constexpr double kStepCount = 1e-9;     ///< slack of ceil(T / dt - slack): 0.3 / 0.1 is 3
inline constexpr double kTimeStepMatch = 1e-9; ///< adaptive reach: step sizes this close are one
inline constexpr double kTimeRound = 1e-14;    ///< times this close are the same instant
/// STL: a window bound this near a multiple of the step is that multiple.
inline constexpr double kStepMultiple = 1e-10;
inline constexpr double kMinTimeStep = 1e-12; ///< below this step size an adaptive pass gives up
inline constexpr double kMinWindow = 1e-6;    ///< verify: the shortest time window over the horizon
inline constexpr double kKrylovMinTimeStep = 1e-10; ///< Krylov verify: below this step it gives up
/// Krylov verify: no halving to a pass of more steps (the ARCH instances need up to 1 024 000).
inline constexpr double kKrylovMaxSteps = 2e7;
inline constexpr double kKrylovError = 1e-10;     ///< Krylov: default tolerance of the bound
inline constexpr double kBatchNormEpsilon = 1e-5; ///< nnBatchNormLayer: the variance's offset
inline constexpr double kVertexMatch = 1e-10;     ///< images of a set this close are one vertex
inline constexpr double kHullMatch = 1e-8;        ///< a hull vertex this close to a candidate is it
inline constexpr double kSymmetricError = 1e-8; ///< an error interval this off-center is symmetric
/// The closed form of the integral of e^{A s} is used only up to this relative error.
inline constexpr double kIntegralError = 1e-9;
/// DAE: the elimination of y needs |I - F^-1 F| of dg/dy = F below this.
inline constexpr double kElimination = 1e-9;
inline constexpr double kLargeInverse = 1e10;   ///< an inverse coefficient beyond this is not used
inline constexpr double kBoxMargin = 1e-10;     ///< the absolute margin of an inflated enclosure
inline constexpr double kContractSlope = 1e-10; ///< a contractor solves for a factor only above it
inline constexpr double kNewtonStep = 1e-10;    ///< a Newton step of this 2-norm ends the iteration
inline constexpr double kInternalConsistency = 1e-9; ///< recomputed bounds agree up to this
inline constexpr double kPreimage = 1e-12;    ///< a Newton residual this small ends the search
inline constexpr double kPreimageStep = 1e-5; ///< a damping factor below this gives up
inline constexpr double kProofRadius = 1e-8;  ///< the radius added to the first box of a proof
inline constexpr double kProofMargin = 1e-9;  ///< a proof's inclusion holds with this margin
inline constexpr double kInnerRadius = 0.01;  ///< inner_approx: the least radius that is halved
inline constexpr double kShrunk = 1e-8;       ///< a factor domain smaller by more has shrunk
/// Nonlinear adaptive: a horizon this close to the step counts as equal.
inline constexpr double kHorizonMatch = 1e-3;
inline constexpr double kSymmetricMatrix = 1e-12; ///< relative asymmetry of a symmetric matrix
inline constexpr double kProbabilitySum = 1e-9;   ///< probabilities sum to 1 up to this
inline constexpr double kNoProbability = 1e-12;   ///< a share of a volume below this is rounding
inline constexpr double kZeroWidth = 1e-8; ///< nonlinear adaptive: a width below this is zero
/// Nonlinear adaptive: the bisection of the gain ends below this residual.
inline constexpr double kGainResidual = 1e-9;
inline constexpr double kGainStep = 1e-6; ///< nonlinear adaptive: or when the gain moves less
/// Nonlinear adaptive: a ratio of step sizes this close to a whole number is one.
inline constexpr double kScalingSlack = 10.0 * 0x1p-52;
inline constexpr double kHorizonEnd = 1e-12; ///< nonlinear adaptive: the time left that ends reach


// Series and iterations ---------------------------------------------------------------------------

inline constexpr double kJacobiOffDiagonal = 1e-30; ///< squared off-diagonal part that ends Jacobi
inline constexpr double kPowerIteration = 1e-15;    ///< relative change that ends a power iteration
inline constexpr double kTiny = 1e-300;             ///< keeps a denominator or a range off zero
inline constexpr double kOdeRelTol = 1e-3; ///< relative tolerance of the step control (ode45)
inline constexpr double kOdeAbsTol = 1e-6; ///< absolute tolerance of the step control (ode45)
inline constexpr double kActivationFitTol = 1e-4;  ///< error of an activation's fit: grid slack
inline constexpr double kRidgeLambda = 1e-3;       ///< ridge regression of an activation's fit
inline constexpr double kSensitivityFloor = 1e-6;  ///< verify: the floor of a sensitivity
inline constexpr double kFradSmoothing = 1e-12;    ///< verify: keeps the F-radius's root smooth
inline constexpr double kAdamEpsilon = 1e-8;       ///< verify: Adam's floor of the step's root
inline constexpr double kHeuristicGradient = 1e-3; ///< verify: the offset of a gradient score
inline constexpr double kVerifiedMargin = 1e-4;    ///< verify: float32 network vs float64 enclosure
inline constexpr double kFoldedMargin = 1e-5;      ///< verify: a folded property's margin (mscn)
inline constexpr double kFoldedMarginTight = 1e-6; ///< verify: nn4sys' folded margin (float64)
inline constexpr double kInverseFloor = 1e-12;     ///< verify: a heuristic's least input of 1 / x
inline constexpr double kEmptySide = 1e-6; ///< verify: a split side beyond the box by this is empty


// Conformance and identification ------------------------------------------------------------------

inline constexpr double kFacetNormal = 1e-6;       ///< conform: a shorter facet normal is none
inline constexpr double kRowViolation = 1e-12;     ///< conform: a row violated by this enters
inline constexpr double kTightRow = 1e-7;          ///< conform: a facet row of this slack is tight
inline constexpr double kActiveRow = 1e-9;         ///< "frob": a row this close is met at the start
inline constexpr double kIndependentRow = 1e-9;    ///< "frob": a row this far from the others' span
inline constexpr double kActiveStep = 1e-9;        ///< "frob": a relative step this short is none
inline constexpr double kActiveMultiplier = 1e-12; ///< "frob": a multiplier below minus this leaves
inline constexpr double kRegionSlack = 1e-6;       ///< hybrid: an invariant's slack at a start
inline constexpr double kInvariantSlack = 1e-9;    ///< hybrid simulate: an invariant's slack
inline constexpr double kGuardSlack = 1e-6;        ///< hybrid simulate: a guard's slack
inline constexpr double kRidgeScale = 1e-10;       ///< identify: a local fit's relative ridge
inline constexpr double kConstantFeature = 1e-9;   ///< identify: a feature this flat is constant
inline constexpr double kZeroVariance = 1e-24;     ///< identify: a state this flat is constant
inline constexpr double kZeroError = 1e-12;        ///< identify: an error this small needs no more


// Powers and pieces -------------------------------------------------------------------------------

inline constexpr int64_t kPowerProduct = 64; ///< integer powers up to this many factors: products
inline constexpr int64_t kMaxPowerGenerators = int64_t{1} << 24; ///< most generators of the powers
inline constexpr int64_t kMaxPieces = int64_t{1} << 24; ///< most intervals that partition returns
inline constexpr double kPolygonCompact = 0.01; ///< polygon compact: CORA's default distance
inline constexpr double kCellTolerance = 1e-12; ///< how close a set is to a cell that it meets
inline constexpr int64_t kVertexCandidates = int64_t{1} << 20; ///< most bases that vertices try
inline constexpr int64_t kSubsetBlock = int64_t{1} << 22;      ///< entries per block of volume


// Linear programs ---------------------------------------------------------------------------------

inline constexpr double kSimplexPivot = 1e-9;    ///< smallest usable tableau entry in a ratio test
inline constexpr double kSimplexOptimal = 1e-9;  ///< reduced costs above -this are optimal
inline constexpr double kSimplexFeasible = 1e-8; ///< relative phase-1 residual that is feasible
/// The relative violation of a row, and gap of the value to its proved bound, up to which the
/// answer of a linear program solver of one's own is taken.
inline constexpr double kLinProgForeign = 1e-6;
/// The relative spread of a factor range that counts as one point.
inline constexpr double kNullSpaceSpread = 1e-12;
inline constexpr double kSimplexTie = 1e-12;    ///< relative gap under which two ratios tie
inline constexpr double kSimplexDrive = 1e-7;   ///< entry that lets an artificial leave the basis
inline constexpr double kLpDistanceZero = 1e-9; ///< a program distance below this counts as 0
inline constexpr double kPolytopeContains = 1e-12; ///< a point beyond a facet by less is inside
inline constexpr double kPolytopeAligned = 1e-12;  ///< polytope: rows closer than this are aligned
inline constexpr double kPolytopeMiddle = 1e-9;    ///< polytope 2D: a row this close is redundant
inline constexpr double kPolytopeSingular = 1e-10; ///< polytope: a singular value below this is 0
inline constexpr double kPolytopeRank = 1e-8;      ///< polytope: a pivot below this (relative) is 0
inline constexpr double kPolytopeVertexInside = 1e-8; ///< polytope: a vertex may break a row by it
inline constexpr double kPolytopeVertexMerge = 1e-9;  ///< polytope: vertices this close are one
inline constexpr double kPolytopeFacet = 1e-9; ///< polytope: a point this close is on a facet
inline constexpr double kPolytopeNnls = 1e-10; ///< polytope: nonnegative least squares stops here
inline constexpr double kPolytopeHausdorff = 1e-10; ///< polytope: tolerance for equal sets
inline constexpr double kPolytopeSum = 1e-10; ///< polytope plus: tolerance for R^n, empty, origin
/// Polytope project: the tolerance of the compaction per step.
inline constexpr double kPolytopeProject = 1e-12;
inline constexpr double kPolytopeCompact = 1e-9; ///< polytope minkDiff in 1D: tol of its compaction
/// Polytope is_intersecting: a program value below this meets.
inline constexpr double kPolytopeMeet = 1e-6;
inline constexpr double kPolytopeFullDim = 1e-9;  ///< polytope isFullDim: an inradius below is zero
inline constexpr double kPolytopeSubspace = 1e-8; ///< polytope isFullDim: a step below is zero
inline constexpr double kPolytopeDistance = 1e-12; ///< polytope distance: tolerance for meeting
inline constexpr double kFixedFactor = 1e-9;       ///< a factor whose range is this narrow is fixed
inline constexpr double kBoundTighter = 1e-8; ///< Fourier-Motzkin: bounds that move less end it


// Mixed-integer programs --------------------------------------------------------------------------

inline constexpr double kMilpInteger = 1e-6;  ///< an LP value this close to an integer is integral
inline constexpr double kMilpRow = 1e-6;      ///< a returned point may miss a row by this much
inline constexpr double kMilpGap = 1e-6;      ///< default absolute and relative optimality gap
inline constexpr double kGuardGap = 1e-6;     ///< a guard that fails is missed by this much
inline constexpr double kMilpRowProof = 1e-7; ///< a relaxation missed by more has no point
inline constexpr double kMilpFixed = 1e-9;    ///< bounds this close fix a variable
inline constexpr double kMilpProgress = 1e-7; ///< smallest relative gain of a tightened bound


// Semidefinite programs ---------------------------------------------------------------------------

inline constexpr double kSemidefGoal = 1e-10;  ///< the residuals and the gap at which it stops
inline constexpr double kSemidefAccept = 1e-7; ///< relative residuals and gap of an optimal answer
inline constexpr double kSemidefRay = 1e-8;    ///< the relative residual of a certificate
/// A direction is read from points farther away than the inverse of this, in the scaled program.
inline constexpr double kSemidefFarPoint = 1e-6;
inline constexpr double kSemidefLeastMu = 1e-6;   ///< the least share of the barrier that is left
inline constexpr double kSemidefShortStep = 1e-8; ///< a step this short ends the iteration
inline constexpr double kSemidefRank = 1e-12;     ///< a pivot below this (relative) is 0


// Spectrahedral shadows ---------------------------------------------------------------------------

/// is_full_dim: a direction of at most this infinity norm does not extend the affine hull.
inline constexpr double kShadowSubspace = 1e-6;
/// rand_point of a shadow: a set this small is a point.
inline constexpr double kShadowPoint = 1e-5;
/// The ball walk in a shadow accepts a step this near the set.
inline constexpr double kShadowStep = 1e-8;
/// The cost of a free diagonal variable in the second try of a program of a shadow.
inline constexpr double kShadowPrice = 1e-8;
/// A recession direction of a shadow lowers the cost by more than this share of it.
inline constexpr double kShadowRay = 1e-5;


// Gains of observers ------------------------------------------------------------------------------

inline constexpr double kObserverRate = 1e-3;  ///< the width at which the search of a rate ends
inline constexpr double kObserverSlack = 1.01; ///< the factor on the least amplification
inline constexpr double kObserverRidge = 1e-3; ///< the ridge of a covariance over its mean


// Ellipsoids --------------------------------------------------------------------------------------

inline constexpr double kEllipsoidNormZero = 1e-10; ///< ellipsoid_norm: smaller values count as 0
inline constexpr double kStripWeight = 1e-4; ///< intersect_strip: the largest weight of Gollamudi
inline constexpr int kFixedPointSteps = 100000; ///< most steps of the fixed point of Halder's sum
inline constexpr double kBoxRadiusMin = 5e-3;  ///< an ellipsoid widens an interval's radius to this
inline constexpr double kVerticesPoint = 1e-8; ///< vertices of a capsule: a point if within this


// Hybrid automata ---------------------------------------------------------------------------------

inline constexpr double kGuardHyperplane = 1e-12; ///< a guard is a hyperplane within this
inline constexpr double kGuardMeet = 1e-8;        ///< a set meets a guard or invariant within this
inline constexpr double kGuardContains = 1e-6; ///< a set inside a halfspace of a guard within this
inline constexpr double kGuardTimePoint = 1e-10; ///< a time-point set on the hyperplane
inline constexpr double kGuardFlat = 1e-12;      ///< zonoGirard: bounds this close are one
/// 100 eps: a center this close to a guard is inside.
inline constexpr double kGuardSide = 100 * std::numeric_limits<double>::epsilon();


// Conformance and identification ------------------------------------------------------------------

inline constexpr double kConformRobustness = 1e-9; ///< conform: default margin of every containment
inline constexpr double kSamplingMatch = 1e-6;     ///< sampling times this close are the same
inline constexpr double kLevenbergStart = 1e-3;    ///< Levenberg-Marquardt: the first damping
inline constexpr double kLevenbergStop = 1e-12; ///< Levenberg-Marquardt: a relative gain that stops
/// linearARX: a coefficient of poly(A) below this is zero.
inline constexpr double kCharacteristicZero = 1e4 * std::numeric_limits<double>::epsilon();


// Geometry of zonotopes and pictures --------------------------------------------------------------

inline constexpr double kDegenerateZonotope = 1e-12; ///< polytope(Z): twice this and below is flat
/// contains(points): a certificate decides only this far from the boundary.
inline constexpr double kContainsMargin = 1e-6;
/// contains(points): the same for "inside" by the facet normals.
inline constexpr double kContainsFacetMargin = 1e-3;
/// contains(points): no certificate if a singular value is below this part of the largest.
inline constexpr double kContainsSpan = 1e-10;
inline constexpr double kParallel3d = 1e-10;   ///< sine of parallel 3d generators; a face plane
inline constexpr double kAngleMerge = 1e-9;    ///< angles this close are one
inline constexpr double kCornerMerge = 1e-9;   ///< corners this close (of the extent) are one
inline constexpr double kRootFloor = 1e-9;     ///< keeps floor(root) from missing an integer root
inline constexpr double kHullExtent = 1e-10;   ///< hull points this close (of the extent) are flat
inline constexpr double kCoplanar = 1e-9;      ///< 1 - cos of the angle below which faces are flat
inline constexpr double kUnionExtent = 1e-9;   ///< distance (of the extent) at which polygons merge
inline constexpr double kConvexCorner = 1e-12; ///< a corner turning back by less is convex
inline constexpr double kPlotResolution = 1e-4; ///< part of the extent that union_polygons thins
inline constexpr double kThinTolerance = 1e-3;  ///< part of the extent that tikz thinning drops
inline constexpr double kColorEqual = 5e-5;     ///< colors this close in every channel are the same
inline constexpr double kPlotEqual = 1e-9;      ///< a style number this close to its default is it
inline constexpr double kAxisRange = 1e-12;     ///< an axis range below this is a point
inline constexpr double kPrintZero = 1e-12;     ///< a coordinate below this prints as 0
inline constexpr double kParallelRows = 1e-12;  ///< unit rows this close (per entry) are parallel
inline constexpr double kRankDrop = 1e-12; ///< a pivot below this part of the largest entry is zero
/// STL: a program value below this means that a polytope meets.
inline constexpr double kStlPolytopeMeet = 1e-8;
/// STL model checking by RTL: a reachable set this close to an unsafe set meets it (CORA: 1e-8).
inline constexpr double kStlUnsafeMeet = 1e-8;
inline constexpr double kTickSlack = 1e-9; ///< part of a step that the last tick may overshoot


// Ellipsoids and sphere partitions ----------------------------------------------------------------

/// A weighted sum of ellipsoid inverses with an eigenvalue below this part of the largest has no
/// inverse: the derivative of the volume is not taken.
inline constexpr double kFamilyRank = 1e-13;
/// The part of the largest value that a root of a secular equation may be off (distance, contains).
inline constexpr double kSecularSlack = 1e-12;
/// A continued fraction of the incomplete beta function ends when its factor is this close to 1.
inline constexpr double kFractionConverged = 1e-15;
/// A value this close to a half is a rounding tie, rounded down (eq_point_set: collar counts).
inline constexpr double kRoundingTie = 1e-9;


// Dual bounds of constrained boxes ----------------------------------------------------------------

/// The weight of |l|^2 / 2 that regularizes the multipliers l (CORA: mu = 1e-5).
inline constexpr double kDualRegular = 1e-5;
/// The smallest smoothing of |x| by sqrt(x^2 + eps^2) in the iteration (CORA: 1e-6).
inline constexpr double kDualSmoothing = 1e-6;

} // namespace numerics

// NOLINTEND(tolerance)

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
