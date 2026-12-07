// algorithms - the algorithms of reach, simulate and verify, as types (CORA's options)
//
// Each algorithm is a struct that holds exactly its own options, with CORA's defaults, a name
// (its Python spelling) and a field list; validate() checks them once per call. A system takes a
// std::variant of the ones it implements, so a wrong combination does not compile.
//
// Syntax:
//           sys.reach(problem, alg::Standard{.time_step = 0.01, .taylor_terms = 4});
//           sys.verify(problem, specs, alg::ReachAvoidZonotope{});
//
// See also: cont_dynamics/cont_dynamics.h, cont_dynamics/linear_sys/linear_sys.h
//
// References:
//    [1] S. Bogomolov, M. Forets, G. Frehse, A. Podelski, C. Schilling. "Decomposing reach set
//        computations with low-dimensional sets and high-dimensional matrices", Information and
//        Computation 289, 2022.
//    [2] M. Althoff. "Reachability analysis of large linear systems with uncertain inputs in the
//        Krylov subspace", IEEE TAC 65(2), 2020, pp. 477-492.
//    [3] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5),
//        2026.
//    [4] J. L. Proctor, S. L. Brunton, J. N. Kutz. "Dynamic mode decomposition with control", SIAM
//        Journal on Applied Dynamical Systems 15(1), 2016, pp. 142-161.
//    [5] S. L. Brunton, J. L. Proctor, J. N. Kutz. "Discovering governing equations from data by
//        sparse identification of nonlinear dynamical systems", PNAS 113(15), 2016, pp. 3932-3937.
//    [6] L. Luetzow, M. Althoff. "Recursive identification of reachset-conformant models using
//        constraint underapproximation", ACC 2025.
//    [7] N. Kochdumper et al. "Robust identification of hybrid automata from noisy data", HSCC
//        2025.
//    [8] D. Arthur, S. Vassilvitskii. "k-means++: the advantages of careful seeding", SODA 2007,
//        pp. 1027-1035.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner, Matthias Althoff, Niklas Kochdumper
// CORA: contDynamics/@linearSys/reach.m
// CORA: contDynamics/@linearSys/verify.m
// CORA: contDynamics/@linearSys/private/priv_reach_fromStart.m
// CORA: contDynamics/@linearSys/private/priv_reach_decomp.m
// CORA: contDynamics/@linearSys/private/priv_reach_krylov.m
// CORA: contDynamics/@contDynamics/reach.m
// CORA: hybridDynamics/@hybridAutomaton/reach.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <type_traits>
#include <variant>
#include <vector>

namespace cora::dynamics::alg {
// The checks of the options -----------------------------------------------------------------------

/// Raises if the step size is not positive and finite (the name of the algorithm in the message).
inline void check_time_step(double time_step, const char *name) {
    if (!(time_step > 0 && time_step < 1e300)) {
        CORA_FAIL(Error::wrong_value,
                  std::string(name) + ": time_step must be positive and finite, got " +
                      std::to_string(time_step) + "; e.g. alg::" + name + "{.time_step = 0.01}");
    }
}

/// A positive step size, checked with the name of the algorithm in the message.
inline void validate_time_step(double time_step, const char *name) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_time_step(time_step, name);
    }
}

/// Raises if the order is below `least` (its name in the message).
inline void check_order(int value, int least, const char *what, const char *name) {
    if (!(value >= least)) {
        CORA_FAIL(Error::wrong_value, std::string(name) + ": " + what + " must be at least " +
                                          std::to_string(least) + ", got " + std::to_string(value));
    }
}

/// An order of at least `least`, checked with its name in the message.
inline void validate_order(int value, int least, const char *what, const char *name) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_order(value, least, what, name);
    }
}

/// Raises if the partition is empty, or its blocks leave a gap or run backwards.
inline void check_partition(const std::vector<std::array<int64_t, 2>> &partition,
                            const char *name) {
    if (!(!partition.empty())) {
        CORA_FAIL(Error::wrong_value,
                  std::string(name) +
                      ": partition must list the blocks of the state, e.g. {{0, 1}, {2, 2}}");
    }
    int64_t next = 0;
    for (const std::array<int64_t, 2> &block : partition) {
        if (!(block[0] == next && block[1] >= block[0])) {
            CORA_FAIL(Error::wrong_value,
                      std::string(name) + ": the blocks of partition must follow each other from 0 "
                                          "without a gap, each [first, last] with first <= last");
        }
        next = block[1] + 1;
    }
}

/// A partition of the state into blocks [first, last] (0-based), non-empty.
inline void validate_partition(const std::vector<std::array<int64_t, 2>> &partition,
                               const char *name) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_partition(partition, name);
    }
}


// Reachability of linear systems ----------------------------------------------------------------

/// CORA's linAlg "standard": the sets of every step are enclosed and propagated.
struct Standard {
    double time_step = 0;    ///< the step size, required
    int taylor_terms = 10;   ///< the order of the Taylor series of the curvature enlargement
    int zonotope_order = 50; ///< with an input set, the order the sets are reduced to per step

    /// The name of the algorithm, "standard".
    static constexpr const char *name = "standard";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &Standard::time_step),
                               field("taylor_terms", &Standard::taylor_terms),
                               field("zonotope_order", &Standard::zonotope_order));
    }

    /// Refuses invalid values of the options.
    void validate() const {
        validate_time_step(time_step, "Standard");
        validate_order(taylor_terms, 1, "taylor_terms", "Standard");
        validate_order(zonotope_order, 1, "zonotope_order", "Standard");
    }
};

/// CORA's linAlg "wrapping-free": the first step is enclosed once and mapped forward.
struct WrappingFree {
    double time_step = 0;  ///< the step size, required
    int taylor_terms = 10; ///< the order of the Taylor series of the curvature enlargement

    /// The name of the algorithm, "wrapping_free".
    static constexpr const char *name = "wrapping_free";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &WrappingFree::time_step),
                               field("taylor_terms", &WrappingFree::taylor_terms));
    }

    /// Refuses invalid values of the options.
    void validate() const {
        validate_time_step(time_step, "WrappingFree");
        validate_order(taylor_terms, 1, "taylor_terms", "WrappingFree");
    }
};

/// CORA's linAlg "fromStart": every step is the first step's solution mapped forward by e^{A k dt},
/// so the error of the sets does not accumulate; the input solutions are summed and reduced.
struct FromStart {
    double time_step = 0;    ///< the step size, required
    int taylor_terms = 10;   ///< the order of the Taylor series of the curvature enlargement
    int zonotope_order = 50; ///< with an input set, the order the input solution is reduced to

    /// The name of the algorithm, "from_start".
    static constexpr const char *name = "from_start";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &FromStart::time_step),
                               field("taylor_terms", &FromStart::taylor_terms),
                               field("zonotope_order", &FromStart::zonotope_order));
    }

    /// Refuses invalid values of the options.
    void validate() const {
        validate_time_step(time_step, "FromStart");
        validate_order(taylor_terms, 1, "taylor_terms", "FromStart");
        validate_order(zonotope_order, 1, "zonotope_order", "FromStart");
    }
};

/// CORA's linAlg "decomp": as fromStart, but the state is split into the blocks of `partition`
/// (0-based [first, last] pairs that cover 0..n-1 in order), and each block is propagated on its
/// own.
struct Decomposition {
    double time_step = 0;    ///< the step size, required
    int taylor_terms = 10;   ///< the order of the Taylor series of the curvature enlargement
    int zonotope_order = 50; ///< with an input set, the order the input solution is reduced to
    std::vector<std::array<int64_t, 2>> partition; ///< the blocks of the state, required

    /// The name of the algorithm, "decomposition".
    static constexpr const char *name = "decomposition";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &Decomposition::time_step),
                               field("taylor_terms", &Decomposition::taylor_terms),
                               field("zonotope_order", &Decomposition::zonotope_order),
                               field("partition", &Decomposition::partition));
    }

    /// Refuses invalid values of the options.
    void validate() const {
        validate_time_step(time_step, "Decomposition");
        validate_order(taylor_terms, 1, "taylor_terms", "Decomposition");
        validate_order(zonotope_order, 1, "zonotope_order", "Decomposition");
        validate_partition(partition, "Decomposition");
    }
};

/// CORA's linAlg "krylov": the center and each generator of the initial set are propagated in
/// their own Krylov subspace, restarted in windows; a window ends where CORALean's error bound
/// (Krylov.errorBoundFloat, for every matrix) would exceed krylov_error. The sets are the output's.
struct Krylov {
    double time_step = 0;    ///< the step size, required
    int taylor_terms = 10;   ///< the order of the Taylor series of the curvature enlargement
    int zonotope_order = 50; ///< the order the sets are reduced to per step
    double krylov_error = numerics::kKrylovError; ///< the tolerance of the error bound per window
    int krylov_step = 20; ///< how much the order of a subspace grows per try

    /// The name of the algorithm, "krylov".
    static constexpr const char *name = "krylov";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &Krylov::time_step),
                               field("taylor_terms", &Krylov::taylor_terms),
                               field("zonotope_order", &Krylov::zonotope_order),
                               field("krylov_error", &Krylov::krylov_error),
                               field("krylov_step", &Krylov::krylov_step));
    }

    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a constant of Krylov is out of its range.
inline void check_krylov(const Krylov &o) {
    if (!(o.krylov_error >= 0 && o.krylov_error < 1e300)) {
        CORA_FAIL(Error::wrong_value, "Krylov: krylov_error must be nonnegative and finite, got " +
                                          std::to_string(o.krylov_error));
    }
}

/// Refuses invalid values of the options.
inline void Krylov::validate() const {
    validate_time_step(time_step, "Krylov");
    validate_order(taylor_terms, 1, "taylor_terms", "Krylov");
    validate_order(zonotope_order, 1, "zonotope_order", "Krylov");
    validate_order(krylov_step, 1, "krylov_step", "Krylov");

    // check inputs
    Validation checks;
    if (checks.on()) {
        check_krylov(*this);
    }
}


// Reachability of linear parametric systems ----------------------------------------------------

/// CORA's reach of linParamSys: the exponential of the matrix set to intermediate_terms as a
/// matrix zonotope and to taylor_terms as interval matrices, then step by step.
struct LinParamStandard {
    double time_step = 0;        ///< the step size, required
    int taylor_terms = 4;        ///< the order of the Taylor series of the exponential
    int zonotope_order = 50;     ///< the order the sets are reduced to per step
    int intermediate_terms = 2;  ///< the terms of the series kept as a matrix zonotope
    bool comp_time_point = true; ///< whether the sets at the step times are computed

    /// The name of the algorithm, "standard".
    static constexpr const char *name = "standard";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &LinParamStandard::time_step),
                               field("taylor_terms", &LinParamStandard::taylor_terms),
                               field("zonotope_order", &LinParamStandard::zonotope_order),
                               field("intermediate_terms", &LinParamStandard::intermediate_terms),
                               field("comp_time_point", &LinParamStandard::comp_time_point));
    }

    /// Refuses invalid values of the options.
    void validate() const {
        validate_time_step(time_step, "LinParamStandard");
        validate_order(zonotope_order, 1, "zonotope_order", "LinParamStandard");
        validate_order(intermediate_terms, 2, "intermediate_terms", "LinParamStandard");
        validate_order(taylor_terms, intermediate_terms, "taylor_terms (>= intermediate_terms)",
                       "LinParamStandard");
    }
};


// Verification of linear systems ----------------------------------------------------------------

/// CORA's verifyAlg "reachavoid:supportFunc": the support function of the affine solution along
/// the specification directions, with an adaptive step size; tunes itself.
struct ReachAvoidSupportFunction {
    /// The name of the algorithm, "reach_avoid_support_function".
    static constexpr const char *name = "reach_avoid_support_function";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() { return std::tuple<>(); }

    /// Refuses invalid values of the options.
    void validate() const {}
};

/// CORA's verifyAlg "reachavoid:zonotope": adaptive zonotope reachable sets with a bound on their
/// error, refined until the outer and inner approximations decide; tunes itself.
struct ReachAvoidZonotope {
    /// The name of the algorithm, "reach_avoid_zonotope".
    static constexpr const char *name = "reach_avoid_zonotope";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() { return std::tuple<>(); }

    /// Refuses invalid values of the options.
    void validate() const {}
};


// Verification with Krylov subspaces --------------------------------------------------------------

/// The Krylov support function algorithm for high-dimensional systems (ARCH-COMP26 AFF RND04-06):
/// the support function of the reachable output set along the specification directions, from the
/// Krylov subspace of each direction under A', with the step halved until every halfspace holds.
struct ReachAvoidKrylov {
    double time_step = 0; ///< the first step size; 0 is t_final / 1000
    double min_time_step = numerics::kKrylovMinTimeStep; ///< the step below which it gives up
    int taylor_terms = 20; ///< the order of the Taylor series of the curvature enlargement
    double krylov_error = numerics::kKrylovError; ///< the tolerance of the error bound per window
    int krylov_step = 50; ///< how much the order of a subspace grows per try

    /// The name of the algorithm, "reach_avoid_krylov".
    static constexpr const char *name = "reach_avoid_krylov";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        // the options of the Python keywords
        return std::make_tuple(field("time_step", &ReachAvoidKrylov::time_step),
                               field("min_time_step", &ReachAvoidKrylov::min_time_step),
                               field("taylor_terms", &ReachAvoidKrylov::taylor_terms),
                               field("krylov_error", &ReachAvoidKrylov::krylov_error),
                               field("krylov_step", &ReachAvoidKrylov::krylov_step));
    }

    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a constant of ReachAvoidKrylov is out of its range.
inline void check_reach_avoid_krylov(const ReachAvoidKrylov &o) {
    if (!(o.time_step >= 0 && o.time_step < 1e300)) {
        CORA_FAIL(Error::wrong_value, "ReachAvoidKrylov: time_step must be nonnegative, got " +
                                          std::to_string(o.time_step));
    }
    if (!(o.krylov_error >= 0 && o.krylov_error < 1e300)) {
        CORA_FAIL(Error::wrong_value,
                  "ReachAvoidKrylov: krylov_error must be nonnegative and finite, got " +
                      std::to_string(o.krylov_error));
    }
}

/// Refuses invalid values of the options.
inline void ReachAvoidKrylov::validate() const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_reach_avoid_krylov(*this);
    }

    // the step, the orders and the error
    validate_time_step(min_time_step, "ReachAvoidKrylov");
    validate_order(taylor_terms, 1, "taylor_terms", "ReachAvoidKrylov");
    validate_order(krylov_step, 1, "krylov_step", "ReachAvoidKrylov");
}


// Simulation ---------------------------------------------------------------------------------

/// The exact solution of a linear system, sampled every time_step.
struct Exact {
    double time_step = 0; ///< the sampling step, required

    /// The name of the algorithm, "exact".
    static constexpr const char *name = "exact";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &Exact::time_step));
    }

    /// Refuses invalid values of the options.
    void validate() const { validate_time_step(time_step, "Exact"); }
};

/// The classical Runge-Kutta method, sampled every time_step with steps of at most max_step.
struct RungeKutta4 {
    double time_step = 0;   ///< the sampling step, required
    double max_step = 1e-3; ///< the largest integration step

    /// The name of the algorithm, "runge_kutta4".
    static constexpr const char *name = "runge_kutta4";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &RungeKutta4::time_step),
                               field("max_step", &RungeKutta4::max_step));
    }

    /// Refuses invalid values of the options.
    void validate() const {
        validate_time_step(time_step, "RungeKutta4");
        validate_time_step(max_step, "RungeKutta4");
    }
};


// Reachability of nonlinear systems -------------------------------------------------------------

/// Raises if the tensor order is neither 2 nor 3.
inline void check_tensor_order(int tensor_order, const char *name) {
    if (!(tensor_order == 2 || tensor_order == 3)) {
        CORA_FAIL(Error::wrong_value, std::string(name) + ": tensor_order must be 2 or 3, got " +
                                          std::to_string(tensor_order));
    }
}

/// The orders of CORA's alg "lin" that NonlinearSys reach and a nonlinear location share: the
/// Taylor order of the linearization error, and the orders the sets of that error are reduced to.
inline void validate_tensor_orders(int tensor_order, int error_order, int intermediate_order,
                                   const char *name) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_tensor_order(tensor_order, name);
    }

    // CORA asks for errorOrder and intermediateOrder only at tensorOrder 3
    if (tensor_order == 3) {
        validate_order(error_order, 1, "error_order (needed at tensor_order 3)", name);
        validate_order(intermediate_order, 1, "intermediate_order (needed at tensor_order 3)",
                       name);
    }
}

/// The linear step of a linearization: closed_form (default), CORA's oneStep in CORALean's closed
/// form; cora, CORA's oneStep with expm and A^-1; coralean, CORALean's reachFloatInput (slower).
enum class LinearStep {
    /// CORA's own linear step.
    cora,
    /// The closed form of the linear step.
    closed_form,
    /// CORALean's linear step.
    coralean,
};

/// The error of a Linearization step at tensor_order 2: region, CORALean's linReachFloat (checks a
/// region once; fails if the time step is too large), or loop, CORA's guess-and-enlarge loop
/// (CORALean's linReachLoopFloat; tensor order 3 always).
enum class ErrorBound {
    /// The error bound over the region of the step.
    region,
    /// The error bound by the loop over the steps.
    loop,
};

/// CORA's alg "lin": each step linearizes at the center of the set (moved half a step along the
/// flow) and bounds the linearization error by the Lagrange remainder of the Taylor expansion of
/// order tensor_order over the reachable set of the step, enlarged until it holds.
struct Linearization {
    double time_step = 0;       ///< the step size, required
    int taylor_terms = 4;       ///< the order of the Taylor series of the linearized system
    int zonotope_order = 50;    ///< the sets are reduced to zonotope_order * n generators
    int tensor_order = 2;       ///< 2: the remainder by the Hessian; 3: by the third derivatives
    int error_order = 0;        ///< tensor_order 3: the order of the set the Hessian maps
    int intermediate_order = 0; ///< tensor_order 3: the order of the error set
    LinearStep linear_step = LinearStep::closed_form; ///< the linear step of the linearized system
    ErrorBound error_bound = ErrorBound::region; ///< the error of tensor_order 2: see ErrorBound

    /// The name of the algorithm, "linearization".
    static constexpr const char *name = "linearization";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &Linearization::time_step),
                               field("taylor_terms", &Linearization::taylor_terms),
                               field("zonotope_order", &Linearization::zonotope_order),
                               field("tensor_order", &Linearization::tensor_order),
                               field("error_order", &Linearization::error_order),
                               field("intermediate_order", &Linearization::intermediate_order),
                               field("linear_step", &Linearization::linear_step),
                               field("error_bound", &Linearization::error_bound));
    }

    /// Refuses invalid values of the options.
    void validate() const {
        validate_time_step(time_step, "Linearization");
        validate_order(taylor_terms, 1, "taylor_terms", "Linearization");
        validate_order(zonotope_order, 1, "zonotope_order", "Linearization");
        validate_tensor_orders(tensor_order, error_order, intermediate_order, "Linearization");
    }
};


// Reachability on polynomial zonotopes ------------------------------------------------------------

/// CORA's alg "poly" [Althoff, HSCC 2013] on polynomial zonotopes: as Linearization at tensor_order
/// 3, but the static linearization error (the Hessian at the expansion point) is a polynomial
/// zonotope that keeps its dependency on the initial set; only the rest is enclosed.
struct Polynomialization {
    double time_step = 0;        ///< the step size, required
    int taylor_terms = 4;        ///< the order of the Taylor series of the linearized system
    int zonotope_order = 50;     ///< the sets are reduced to zonotope_order * n generators
    int tensor_order = 3;        ///< 3 only: the Hessian as a set, the third derivatives as a box
    int error_order = 10;        ///< the order of the sets the Hessian maps
    int intermediate_order = 50; ///< the order of the error sets

    // the name and the fields, for the algorithm tables of Python and the checks
    static constexpr const char *name = "polynomialization";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        // every field by its name
        return std::make_tuple(field("time_step", &Polynomialization::time_step),
                               field("taylor_terms", &Polynomialization::taylor_terms),
                               field("zonotope_order", &Polynomialization::zonotope_order),
                               field("tensor_order", &Polynomialization::tensor_order),
                               field("error_order", &Polynomialization::error_order),
                               field("intermediate_order", &Polynomialization::intermediate_order));
    }

    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a constant of Polynomialization is out of its range.
inline void check_polynomialization(const Polynomialization &o) {
    if (!(o.tensor_order == 3)) {
        CORA_FAIL(Error::not_supported,
                  std::string("Polynomialization: only tensor_order 3 is ported (the Hessian as a "
                              "set); order 2 has no static error and CORA's poly needs order > 2"));
    }
}

/// Refuses invalid values of the options.
inline void Polynomialization::validate() const {
    validate_time_step(time_step, "Polynomialization");
    validate_order(taylor_terms, 1, "taylor_terms", "Polynomialization");
    validate_order(zonotope_order, 1, "zonotope_order", "Polynomialization");
    validate_tensor_orders(tensor_order, error_order, intermediate_order, "Polynomialization");

    // check inputs
    Validation checks;
    if (checks.on()) {
        check_polynomialization(*this);
    }
}


// Adaptive linearization --------------------------------------------------------------------------

/// CORA's alg "lin-adaptive" [Wetzlinger et al., NAHS 2022] as CORALean repairs it
/// (reachAdaptiveFloat): step size, tensor order (2 or 3) and horizon are tuned from the
/// abstraction error. The constants are CORA's: zeta_z is its redFactor.
struct LinearizationAdaptive {
    double zeta_z = 0.0005;   ///< the share of the width a reduction may add (redFactor)
    double decr_factor = 0.9; ///< the factor by which a step size is scaled down while tuning
    std::vector<double> zeta_phi{0.85, 0.76, 0.68}; ///< the step size gain per order (0, 1, 2)
    double zeta_k = 0.9;       ///< below this gain of the tensor order, the lower order is kept
    int taylor_terms = 10;     ///< the least order of the Taylor series of the linear step
    int zonotope_order = 1000; ///< the order of Girard's reduction inside the linear step
    int fuel = 10000;          ///< the bound of every loop CORA writes as while true
    LinearStep linear_step = LinearStep::closed_form; ///< the linear step of the linearized system

    // the name and the fields, for the algorithm tables of Python and the checks
    static constexpr const char *name = "linearization_adaptive";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("zeta_z", &LinearizationAdaptive::zeta_z),
                               field("decr_factor", &LinearizationAdaptive::decr_factor),
                               field("zeta_phi", &LinearizationAdaptive::zeta_phi),
                               field("zeta_k", &LinearizationAdaptive::zeta_k),
                               field("taylor_terms", &LinearizationAdaptive::taylor_terms),
                               field("zonotope_order", &LinearizationAdaptive::zonotope_order),
                               field("fuel", &LinearizationAdaptive::fuel),
                               field("linear_step", &LinearizationAdaptive::linear_step));
    }
    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a constant of LinearizationAdaptive is out of its range.
inline void check_linearization_adaptive(const LinearizationAdaptive &o) {
    if (!(o.zeta_z > 0 && o.zeta_z < 1 && o.zeta_k > 0 && o.zeta_k < 1 && o.decr_factor > 0 &&
          o.decr_factor < 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("LinearizationAdaptive: zeta_z, zeta_k and decr_factor "
                              "must lie in (0, 1)"));
    }
    if (!(o.zeta_phi.size() == 3)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("LinearizationAdaptive: zeta_phi needs three entries"));
    }
    if (!(o.fuel >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("LinearizationAdaptive: fuel must be at least 1"));
    }
}

/// Refuses invalid values of the options.
inline void LinearizationAdaptive::validate() const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_linearization_adaptive(*this);
    }

    validate_order(taylor_terms, 1, "taylor_terms", "LinearizationAdaptive");
    validate_order(zonotope_order, 1, "zonotope_order", "LinearizationAdaptive");
}


/// CORA's alg "poly-adaptive" [Wetzlinger et al., NAHS 2022] on polynomial zonotopes as CORALean
/// repairs it (reachPolyAdaptiveFloat): step size and horizon are tuned from the abstraction error,
/// the tensor order is 3. The constants are CORA's: zeta_z is its redFactor.
struct PolynomializationAdaptive {
    double zeta_z = 0.0001;   ///< the share of the width a reduction may add (redFactor)
    double decr_factor = 0.9; ///< the factor by which a step size is scaled down while tuning
    std::vector<double> zeta_phi{0.80, 0.75, 0.63}; ///< the step size gain per order (0, 1, 2)
    double d_h_used = 0.3;      ///< the share of zeta_z the step size tuning counts per reduction
    int taylor_terms = 10;      ///< the least order of the Taylor series of the linear step
    int max_dep_gen_order = 50; ///< the sets keep at most this order * n dependent generators
    double max_poly_zono_ratio = 0.05; ///< above this ratio of the independent volume: restructure
    int fuel = 10000;                  ///< the bound of every loop CORA writes as while true

    // the name and the fields, for the algorithm tables of Python and the checks
    static constexpr const char *name = "polynomialization_adaptive";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("zeta_z", &PolynomializationAdaptive::zeta_z),
            field("decr_factor", &PolynomializationAdaptive::decr_factor),
            field("zeta_phi", &PolynomializationAdaptive::zeta_phi),
            field("d_h_used", &PolynomializationAdaptive::d_h_used),
            field("taylor_terms", &PolynomializationAdaptive::taylor_terms),
            field("max_dep_gen_order", &PolynomializationAdaptive::max_dep_gen_order),
            field("max_poly_zono_ratio", &PolynomializationAdaptive::max_poly_zono_ratio),
            field("fuel", &PolynomializationAdaptive::fuel));
    }
    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a constant of PolynomializationAdaptive is out of its range.
inline void check_polynomialization_adaptive(const PolynomializationAdaptive &o) {
    if (!(o.zeta_z > 0 && o.zeta_z < 1 && o.decr_factor > 0 && o.decr_factor < 1 &&
          o.d_h_used > 0 && o.d_h_used <= 1 && o.max_poly_zono_ratio > 0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("PolynomializationAdaptive: zeta_z, decr_factor and "
                              "d_h_used must lie in (0, 1], max_poly_zono_ratio above 0"));
    }
    if (!(o.zeta_phi.size() == 3)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("PolynomializationAdaptive: zeta_phi needs three entries"));
    }
    if (!(o.fuel >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("PolynomializationAdaptive: fuel must be at least 1"));
    }
}

/// Refuses invalid values of the options.
inline void PolynomializationAdaptive::validate() const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_polynomialization_adaptive(*this);
    }

    validate_order(taylor_terms, 1, "taylor_terms", "PolynomializationAdaptive");
    validate_order(max_dep_gen_order, 1, "max_dep_gen_order", "PolynomializationAdaptive");
}


// Reachability of nonlinear differential-algebraic systems --------------------------------------

/// CORA's alg "lin" of nonlinDASys [Althoff, Krogh, TAC 2014]: each step linearizes f and g at the
/// center of the set, eliminates y, and bounds the linearization error by the Lagrange remainder
/// of the second order, enlarged from the step before's until it holds.
struct DaeLinearization {
    double time_step = 0;    ///< the step size, required
    int taylor_terms = 4;    ///< the order of the Taylor series of the linearized system
    int zonotope_order = 50; ///< the sets are reduced to zonotope_order * n generators
    int tensor_order = 2;    ///< 2 only: the remainder by the Hessian over the reachable set
    int error_order = 3;     ///< the order of the set the Hessians map (Girard)
    std::vector<double> max_error_x{}; ///< the largest error per state (maxError_x); empty: Inf
    std::vector<double> max_error_y{}; ///< the largest error per constraint (maxError_y)

    /// The name of the algorithm, "dae_linearization".
    static constexpr const char *name = "dae_linearization";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &DaeLinearization::time_step),
                               field("taylor_terms", &DaeLinearization::taylor_terms),
                               field("zonotope_order", &DaeLinearization::zonotope_order),
                               field("tensor_order", &DaeLinearization::tensor_order),
                               field("error_order", &DaeLinearization::error_order),
                               field("max_error_x", &DaeLinearization::max_error_x),
                               field("max_error_y", &DaeLinearization::max_error_y));
    }

    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a constant of DaeLinearization is out of its range.
inline void check_dae_linearization(const DaeLinearization &o) {
    if (!(o.tensor_order == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("DaeLinearization: only tensor_order 2 is ported (the Hessian over "
                              "the reachable set); order 3 is CORA's priv_linError_thirdOrder"));
    }
}

/// Refuses invalid values of the options.
inline void DaeLinearization::validate() const {
    // the step, the orders and the tensor order
    validate_time_step(time_step, "DaeLinearization");
    validate_order(taylor_terms, 1, "taylor_terms", "DaeLinearization");
    validate_order(zonotope_order, 1, "zonotope_order", "DaeLinearization");
    validate_order(error_order, 1, "error_order", "DaeLinearization");

    // check inputs
    Validation checks;
    if (checks.on()) {
        check_dae_linearization(*this);
    }
}


// Reachability of hybrid automata --------------------------------------------------------------

/// How a guard intersection is enclosed (CORA's options.enclose): in the axes ("box"), in the
/// principal axes of the generators ("pca"), or orthogonal to the flow ("flow"). Several give a
/// zonotope bundle, the intersection of the enclosures.
enum class Enclose {
    /// Enclose the set by a box.
    box,
    /// Enclose the set by the box of its principal axes.
    pca,
    /// Enclose the set by a box along the flow.
    flow,
};

/// How a cut by a polytope guard is boxed (CORALean's `BoxMethod`): by Fourier-Motzkin passes
/// ("fm", looser than CORA), by checked dual solutions of CORA's programs ("cert", as tight as
/// CORA), or by the cut of both ("both").
enum class CutBox {
    /// Cut the box by the forward-mapped set.
    fm,
    /// Cut the box by the certificate.
    cert,
    /// Cut the box by both.
    both,
};

/// Raises if no enclosure method is named.
inline void check_enclose(const std::vector<Enclose> &enclose, const char *name) {
    if (!(!enclose.empty())) {
        CORA_FAIL(Error::wrong_value,
                  std::string(name) + ": enclose must name a method, e.g. {Enclose::box}");
    }
}

/// The enclosure methods of a guard intersection, one at least.
inline void validate_enclose(const std::vector<Enclose> &enclose, const char *name) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_enclose(enclose, name);
    }
}

/// CORA's guardIntersect "zonoGirard": the intersection of each set with the hyperplane of the
/// guard, bounded per axis of the basis by Girard's 2-D zonogon search.
struct ZonoGirard {
    std::vector<Enclose> enclose{Enclose::box}; ///< the bases of the enclosure

    /// The name of the algorithm, "zono_girard".
    static constexpr const char *name = "zono_girard";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("enclose", &ZonoGirard::enclose));
    }

    /// Refuses invalid values of the options.
    void validate() const { validate_enclose(enclose, "ZonoGirard"); }
};

/// CORA's guardIntersect "nondetGuard": the sets are enclosed by one box per basis first, then
/// intersected with the guard as constrained zonotopes; for large uncertain guards.
struct NondetGuard {
    std::vector<Enclose> enclose{Enclose::box}; ///< the bases of the enclosure
    CutBox box = CutBox::fm;                    ///< how a cut is boxed
    int fm_passes = 10;                         ///< the Fourier-Motzkin passes of box fm and both

    /// The name of the algorithm, "nondet_guard".
    static constexpr const char *name = "nondet_guard";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("enclose", &NondetGuard::enclose),
                               field("box", &NondetGuard::box),
                               field("fm_passes", &NondetGuard::fm_passes));
    }

    /// Refuses invalid values of the options.
    void validate() const {
        validate_enclose(enclose, "NondetGuard");
        validate_order(fm_passes, 0, "fm_passes", "NondetGuard");
    }
};

/// CORA's guardIntersect "conZonotope": each set, reduced to guard_order, is intersected with the
/// guard as a constrained zonotope, and the union is enclosed per basis.
struct ConZonotopeGuard {
    std::vector<Enclose> enclose{Enclose::box}; ///< the bases of the enclosure
    int guard_order = 0; ///< the order the sets are reduced to first, required (CORA's guardOrder)
    CutBox box = CutBox::fm; ///< how a cut is boxed
    int fm_passes = 10;      ///< the Fourier-Motzkin passes of box fm and both

    /// The name of the algorithm, "con_zonotope".
    static constexpr const char *name = "con_zonotope";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("enclose", &ConZonotopeGuard::enclose),
                               field("guard_order", &ConZonotopeGuard::guard_order),
                               field("box", &ConZonotopeGuard::box),
                               field("fm_passes", &ConZonotopeGuard::fm_passes));
    }

    /// Refuses invalid values of the options.
    void validate() const {
        validate_enclose(enclose, "ConZonotopeGuard");
        validate_order(guard_order, 1, "guard_order", "ConZonotopeGuard");
        validate_order(fm_passes, 0, "fm_passes", "ConZonotopeGuard");
    }
};

/// The guard intersection methods (CORA's options.guardIntersect).
using GuardIntersect = std::variant<ZonoGirard, NondetGuard, ConZonotopeGuard>;

/// CORA's reach of a hybridAutomaton with linAlg "standard": in each location the algorithm
/// Standard (a NonlinearSys flow: Linearization) until the sets leave the invariant, then one
/// jump per hit guard.
struct HybridStandard {
    std::vector<double> time_step; ///< one step size, or one per location, required
    int taylor_terms = 10;         ///< the order of the Taylor series of the curvature enlargement
    int zonotope_order = 50;       ///< the order the sets are reduced to per step
    int intermediate_terms = 2;    ///< a LinParamSys flow: its LinParamStandard::intermediate_terms
    int tensor_order = 2;          ///< a NonlinearSys flow: its Linearization::tensor_order
    int error_order = 0;           ///< a NonlinearSys flow: its Linearization::error_order
    int intermediate_order = 0;    ///< a NonlinearSys flow: its Linearization::intermediate_order
    bool polynomialization = false; ///< a NonlinearSys flow: alg::Polynomialization (poly sets)
    GuardIntersect guard_intersect = ZonoGirard{};    ///< how the guards are intersected
    LinearStep linear_step = LinearStep::closed_form; ///< a NonlinearSys flow: its
                                                      ///< Linearization::linear_step; a LinearSys
                                                      ///< flow: coralean runs CORALean's
                                                      ///< reachFloatInput
    bool check_flow = true; ///< CORA's checkFlow: drop the sets whose flow cannot cross a guard
    bool time_point_swap = true; ///< in CORA a lone hit of a hyperplane takes the next time point
    bool check_flow_certified = true; ///< a LinearSys flow: CORALean's checkFlow (the guard normal
                                      ///< oriented by an invariant row, a set dropped only where
                                      ///< the flow is certified inward)
    /// How the error of the linearization is bounded.
    ErrorBound error_bound = ErrorBound::region;

    // the fields as Python sees them, and their checks
    static constexpr const char *name = "standard";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        // one entry per member, in the order of the struct
        return std::make_tuple(field("time_step", &HybridStandard::time_step),
                               field("taylor_terms", &HybridStandard::taylor_terms),
                               field("zonotope_order", &HybridStandard::zonotope_order),
                               field("intermediate_terms", &HybridStandard::intermediate_terms),
                               field("tensor_order", &HybridStandard::tensor_order),
                               field("error_order", &HybridStandard::error_order),
                               field("intermediate_order", &HybridStandard::intermediate_order),
                               field("polynomialization", &HybridStandard::polynomialization),
                               field("guard_intersect", &HybridStandard::guard_intersect),
                               field("linear_step", &HybridStandard::linear_step),
                               // the filter of the jumps
                               field("check_flow", &HybridStandard::check_flow),
                               field("time_point_swap", &HybridStandard::time_point_swap),
                               field("check_flow_certified", &HybridStandard::check_flow_certified),
                               field("error_bound", &HybridStandard::error_bound));
    }

    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a constant of HybridStandard is out of its range.
inline void check_hybrid_standard(const HybridStandard &o) {
    if (!(!o.time_step.empty())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("HybridStandard: time_step must give one step size, or one per "
                              "location, e.g. {.time_step = {0.01}}"));
    }
}

/// Refuses invalid values of the options.
inline void HybridStandard::validate() const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_hybrid_standard(*this);
    }

    // every step size and order, then the guard method
    for (double dt : time_step) {
        validate_time_step(dt, "HybridStandard");
    }
    validate_order(taylor_terms, 1, "taylor_terms", "HybridStandard");
    validate_order(zonotope_order, 1, "zonotope_order", "HybridStandard");
    validate_order(intermediate_terms, 2, "intermediate_terms", "HybridStandard");
    validate_tensor_orders(tensor_order, error_order, intermediate_order, "HybridStandard");
    std::visit([](const auto &g) { g.validate(); }, guard_intersect);
}


// Reachability of sampled nonlinear systems -------------------------------------------------------

/// CORA's alg "lin" for the discrete-time nonlinear system x(k+1) = f(x(k), u(k)): each step
/// linearizes at the center of the set and bounds the linearization error by the Lagrange
/// remainder of tensor_order; the step is the system's sampling time.
struct DiscreteLinearization {
    int zonotope_order = 50;        ///< the sets are reduced to zonotope_order * n generators
    int tensor_order = 2;           ///< the order of the remainder of the dynamics: 2 or 3
    int error_order = 1;            ///< the order the set is reduced to before the Hessian maps it
    int tensor_order_output = 2;    ///< the order of the remainder of the output equation: 2 or 3
    bool compute_output_set = true; ///< whether the output sets are computed (else the states)

    /// The name of the algorithm, "linearization".
    static constexpr const char *name = "linearization";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("zonotope_order", &DiscreteLinearization::zonotope_order),
            field("tensor_order", &DiscreteLinearization::tensor_order),
            field("error_order", &DiscreteLinearization::error_order),
            field("tensor_order_output", &DiscreteLinearization::tensor_order_output),
            field("compute_output_set", &DiscreteLinearization::compute_output_set));
    }

    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a constant of DiscreteLinearization is out of its range.
inline void check_discrete_linearization(const DiscreteLinearization &o) {
    if (!(o.tensor_order == 2 || o.tensor_order == 3)) {
        CORA_FAIL(Error::wrong_value, "DiscreteLinearization: tensor_order must be 2 or 3, got " +
                                          std::to_string(o.tensor_order));
    }
    if (!(o.tensor_order_output == 2 || o.tensor_order_output == 3)) {
        CORA_FAIL(Error::wrong_value,
                  "DiscreteLinearization: tensor_order_output must be 2 or 3, got " +
                      std::to_string(o.tensor_order_output));
    }
}

/// Refuses invalid values of the options.
inline void DiscreteLinearization::validate() const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_discrete_linearization(*this);
    }

    // the orders of the sets, then the two tensor orders
    validate_order(zonotope_order, 1, "zonotope_order", "DiscreteLinearization");
    validate_order(error_order, 1, "error_order", "DiscreteLinearization");
}


/// CORA's linAlg "standard" of linearSysDT: R(k+1) = A R(k) + B (U + u(k)) + c + E W, reduced to
/// zonotope_order * n generators (Girard) after every step.
struct DiscreteStandard {
    int zonotope_order = 50; ///< the sets are reduced to zonotope_order * n generators

    /// The name of the algorithm, "standard".
    static constexpr const char *name = "standard";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("zonotope_order", &DiscreteStandard::zonotope_order));
    }

    /// Refuses invalid values of the options.
    void validate() const {
        validate_order(zonotope_order, 1, "zonotope_order", "DiscreteStandard");
    }
};


// Conformance and identification ----------------------------------------------------------------

/// CORA's conform "white" [3]: the generators of the uncertain sets are scaled by factors alpha in
/// [a_min, a_max] and their centers moved by at most cp_lim, so that every measured output lies in
/// the reachable output set (task "reg") or the set reaches its class (task "class") at least cost.
struct ConformWhite {
    std::string constraints = "auto"; ///< "gen", "half" (the facets), "auto": half if it can
    std::string cost = "interval";    ///< "interval" (a linear program) or "frob" (quadratic)
    std::string task = "reg";         ///< "reg": y in the set; "class": a point of the set wins y
    double robustness = numerics::kConformRobustness;        ///< the margin of every containment
    double a_min = 0;                                        ///< the least scaling factor
    double a_max = std::numeric_limits<double>::infinity();  ///< the largest scaling factor
    double cp_lim = std::numeric_limits<double>::infinity(); ///< the largest move of a center
    std::vector<double> weights = {}; ///< the weight of each step in the cost (CORA's w; ones)
    std::vector<double> P = {}; ///< the weight (p, p) of the "frob" cost, row-major; the identity
    int num_rotations = 0;      ///< random rotations added to the "interval" cost
    int seed = 0;               ///< the seed of the rotations
    int num_outliers = 0;       ///< test cases that may lie outside the sets
    std::string outlier_method = "rmse"; ///< "rmse", "search" or "greedy" (CORA's searchG)
    std::string recursive = "";          ///< "", "alpha" or "unsico": batches of test cases [6]
    int batch_size = 50;                 ///< the test cases of a batch
    double forgetting = 1;               ///< the factor of the bounds of the earlier batches
    double forgetting_cost = 1;          ///< the factor of the cost of the earlier batches
    int num_points = 1;                  ///< "unsico": the optimal points the constraints keep
    int num_clusters = 10;               ///< "unsico": the clusters of the constraints

    /// The name of the algorithm, "white".
    static constexpr const char *name = "white";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("constraints", &ConformWhite::constraints), field("cost", &ConformWhite::cost),
            field("task", &ConformWhite::task), field("robustness", &ConformWhite::robustness),
            field("a_min", &ConformWhite::a_min), field("a_max", &ConformWhite::a_max),
            field("cp_lim", &ConformWhite::cp_lim), field("weights", &ConformWhite::weights),
            field("P", &ConformWhite::P), field("num_rotations", &ConformWhite::num_rotations),
            field("seed", &ConformWhite::seed), field("num_outliers", &ConformWhite::num_outliers),
            field("outlier_method", &ConformWhite::outlier_method),
            field("recursive", &ConformWhite::recursive),
            field("batch_size", &ConformWhite::batch_size),
            field("forgetting", &ConformWhite::forgetting),
            field("forgetting_cost", &ConformWhite::forgetting_cost),
            field("num_points", &ConformWhite::num_points),
            field("num_clusters", &ConformWhite::num_clusters));
    }

    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a value is none of the names (`what` names the option).
inline void check_one_of(const std::string &value, const std::vector<std::string> &names,
                         const char *what) {
    if (!(std::find(names.begin(), names.end(), value) != names.end())) {
        std::string list;
        for (const std::string &n : names) {
            list += " '" + n + "'";
        }
        CORA_FAIL(Error::wrong_value, std::string("ConformWhite: ") + what + " must be one of" +
                                          list + ", got '" + value + "'");
    }
}

/// Raises if a name, a bound, a weight, a count or a factor of ConformWhite is out of its range.
inline void check_conform_white(const ConformWhite &o) {
    // the names: the constraints, the cost, the task, the outliers and the recursion
    check_one_of(o.constraints, {"gen", "half", "auto"}, "constraints");
    check_one_of(o.cost, {"interval", "frob"}, "cost");
    check_one_of(o.task, {"reg", "class"}, "task");
    check_one_of(o.outlier_method, {"rmse", "search", "greedy"}, "outlier_method");
    check_one_of(o.recursive, {"", "alpha", "unsico"}, "recursive");

    // the bounds of the factors and the centers, the weights
    if (!(o.a_min >= 0 && o.a_max >= o.a_min && o.cp_lim >= 0 && o.robustness >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("ConformWhite: need 0 <= a_min <= a_max, cp_lim >= 0 "
                              "and robustness >= 0"));
    }
    for (const double w : o.weights) {
        if (!(w >= 0)) {
            CORA_FAIL(Error::wrong_value, std::string("ConformWhite: the weights must be >= 0"));
        }
    }

    // the counts and the factors of the recursion
    if (!(o.num_rotations >= 0 && o.num_outliers >= 0 && o.batch_size >= 1 && o.num_points >= 1 &&
          o.num_clusters >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("ConformWhite: num_rotations and num_outliers must be "
                              ">= 0, batch_size, num_points and num_clusters >= 1"));
    }
    if (!(o.forgetting > 0 && o.forgetting_cost >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("ConformWhite: need forgetting > 0 and forgetting_cost >= 0"));
    }
}

/// Refuses invalid values of the options.
inline void ConformWhite::validate() const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_conform_white(*this);
    }
}

/// CORA's identify "dmd" [4]: the least-squares fit of the next state (derivative, output) over the
/// regressors ([x; 1; u] or the templates phi), one candidate per rank of their singular value
/// decomposition; the candidate whose simulation fits the data best.
struct Dmd {
    /// The name of the algorithm, "dmd".
    static constexpr const char *name = "dmd";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() { return std::make_tuple(); }

    /// Refuses invalid values of the options.
    void validate() const {}
};

/// CORA's identify "opt": the coefficients ([A c B] or of the templates) of the least squared error
/// of the simulated trajectories, by Levenberg-Marquardt with exact Jacobians from the fit of Dmd.
struct SimulationFit {
    int max_iterations = 100; ///< the most Levenberg-Marquardt steps

    /// The name of the algorithm, "opt".
    static constexpr const char *name = "opt";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("max_iterations", &SimulationFit::max_iterations));
    }

    /// Refuses invalid values of the options.
    void validate() const { validate_order(max_iterations, 1, "max_iterations", "SimulationFit"); }
};

/// CORA's identify "sparse", SINDy [5]: the support of the coefficients by sequentially
/// thresholded least squares (|c| < threshold dropped, the rest refit), then the rank of the
/// dynamic mode decomposition on that support whose simulation fits best (CORA's refinement).
struct Sparse {
    double threshold = 1e-2; ///< the smallest magnitude of a coefficient that is kept
    int iterations = 10;     ///< the most rounds of thresholding

    /// The name of the algorithm, "sparse".
    static constexpr const char *name = "sparse";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("threshold", &Sparse::threshold),
                               field("iterations", &Sparse::iterations));
    }

    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a constant of Sparse is out of its range.
inline void check_sparse(const Sparse &o) {
    if (!(o.threshold >= 0 && o.threshold < std::numeric_limits<double>::infinity())) {
        CORA_FAIL(Error::wrong_value, std::string("Sparse: the threshold must be >= 0 and finite"));
    }
}

/// Refuses invalid values of the options.
inline void Sparse::validate() const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_sparse(*this);
    }

    validate_order(iterations, 1, "iterations", "Sparse");
}


/// CORA's identify "nested": for every state, each of 36 templates op(g1(a1'v), g2(a2'v)) with
/// v = [x; u; 1], g in {z, 1/z, sin z, cos z} and op in {+, *} (and g1(a1'v) alone), fit by
/// Levenberg-Marquardt from a = 1 (CORA's fmincon start); the template of least squared error.
struct Nested {
    int max_iterations = 100; ///< the most Levenberg-Marquardt steps per template

    /// The name of the algorithm, "nested".
    static constexpr const char *name = "nested";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("max_iterations", &Nested::max_iterations));
    }

    /// Refuses invalid values of the options.
    void validate() const { validate_order(max_iterations, 1, "max_iterations", "Nested"); }
};

/// The algorithms of each system and operation; the first is the default of Python.
using LinearReach = std::variant<Standard, WrappingFree, FromStart, Decomposition>;
/// The algorithms that verify a linear system.
using LinearVerify = std::variant<ReachAvoidSupportFunction, ReachAvoidZonotope, ReachAvoidKrylov>;
/// The algorithms that simulate a linear system.
using LinearSimulate = std::variant<Exact>;
/// The algorithms that compute the reachable set of a nonlinear system.
using NonlinearReach = std::variant<Linearization, LinearizationAdaptive>;
/// The algorithms that compute the reachable set of a nonlinear system with polynomial zonotopes.
using PolyNonlinearReach = std::variant<Polynomialization, Linearization>;
/// The algorithms that compute the reachable set of a linear parametric system.
using LinParamReach = std::variant<LinParamStandard>;
/// The algorithms that simulate a nonlinear system.
using NonlinearSimulate = std::variant<RungeKutta4>;
/// The algorithms that compute the reachable set of a discrete-time nonlinear system.
using DiscreteReach = std::variant<DiscreteLinearization>;


// Identification of hybrid automata ---------------------------------------------------------------

/// CORA's hybridAutomaton.identify [7]: the points clustered by the affine models of windows
/// around them (k-means [8], then each point to the best-fitting cluster model), one location per
/// cluster, and an exit surface per observed switch or jump as invariant and guard.
struct HybridIdentify {
    int max_locations = 10;  ///< the most clusters tried (CORA: 10)
    double threshold = 0.1;  ///< CORA's thres: the least relative gain of one more cluster
    double jump_factor = 10; ///< a step this many times the median step (scaled) is a jump
    int window = 0;          ///< the points of a local model; 0: 2 (n + 1 + m) + 1
    int replicates = 10;     ///< the k-means replicates (CORA: 10)
    int seed = 0;            ///< the seed of k-means

    /// The name of the algorithm, "clustering".
    static constexpr const char *name = "clustering";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("max_locations", &HybridIdentify::max_locations),
                               field("threshold", &HybridIdentify::threshold),
                               field("jump_factor", &HybridIdentify::jump_factor),
                               field("window", &HybridIdentify::window),
                               field("replicates", &HybridIdentify::replicates),
                               field("seed", &HybridIdentify::seed));
    }

    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a constant of HybridIdentify is out of its range.
inline void check_hybrid_identify(const HybridIdentify &o) {
    // the counts, then the threshold and the factor of the jumps
    if (!(o.max_locations >= 1 && o.replicates >= 1 && o.window >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("HybridIdentify: max_locations and replicates must be >= 1, "
                              "window >= 0"));
    }
    if (!(o.threshold >= 0 && o.threshold <= 1 && o.jump_factor > 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("HybridIdentify: need 0 <= threshold <= 1 and jump_factor > 1"));
    }
}

/// Refuses invalid values of the options.
inline void HybridIdentify::validate() const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_hybrid_identify(*this);
    }
}


/// The algorithms that check the conformance of a system.
using Conform = std::variant<ConformWhite>;
/// The algorithms that compute the reachable set of a discrete-time linear system.
using LinearDiscreteReach = std::variant<DiscreteStandard>;
/// The algorithms that identify a linear system.
using LinearIdentify = std::variant<Dmd, SimulationFit>;
/// The algorithms that identify a nonlinear system.
using NonlinearIdentify = std::variant<Dmd, SimulationFit, Sparse, Nested>;
/// The algorithms that compute the reachable set of a differential-algebraic system.
using DaeReach = std::variant<DaeLinearization>;
/// The algorithms that compute the reachable set of a hybrid automaton.
using HybridReach = std::variant<HybridStandard>;

/// The name of the algorithm a variant holds.
template <class Variant>
const char *name_of(const Variant &alg) {
    return std::visit([](const auto &a) { return std::decay_t<decltype(a)>::name; }, alg);
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
