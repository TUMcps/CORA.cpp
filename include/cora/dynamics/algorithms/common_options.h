// common_options - the options that several algorithms share, defined once
//
// The options that several algorithms use, each defined once: its description, its limits and so
// the message that refuses a wrong value. An algorithm lists the ones it uses in its fields(), as
// is (options::time_step), with a detail changed (options::zonotope_order.but({.min = 2})) or with
// an option of its own (options::range(0.0, 1.0)); the default stays in the struct, so {.time_step
// = 0.1} works. The values stay plain numbers: an option only describes what is allowed. Python
// reads the descriptions and limits from the fields. time_step is at most t_final of the problem;
// the rules across options hold for every algorithm that has all their options, matched by kind.
//
// Syntax:
//           field("time_step", &S::time_step, options::time_step)
//           requires_when(tensor_order == 3, {error_order, intermediate_order}, 2)
//
// See also: algorithms/standard.h, algorithms/algorithm.h
//
// References: none (the options of the algorithms, not a method)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA checks each option in each algorithm by its own code

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/options.h"

namespace cora::dynamics::alg::options {
// The builders ----------------------------------------------------------------------------------

using cora::option::at_least;
using cora::option::entries;
using cora::option::nonnegative;
using cora::option::one_of;
using cora::option::open_range;
using cora::option::positive;
using cora::option::range;


// The common options -----------------------------------------------------------------------------

/// The step size, positive and finite.
inline constexpr cora::option::Option time_step{.doc = "the step size of the time discretization",
                                                .min = 0,
                                                .min_open = true,
                                                .finite = true,
                                                .example = "0.01",
                                                .kind = "time_step",
                                                .at_most_problem = "t_final"};

/// The sampling step of a simulation, 0 or positive and finite: 0 (the default) samples at every
/// integration step (dense output), a positive step at its multiples.
inline constexpr cora::option::Option sampling_step = time_step.but(
    {.doc = "the sampling step of the trajectory; 0: every integration step (dense output)",
     .min_open = false});

/// The order of the Taylor series, at least 1.
inline constexpr cora::option::Option taylor_terms{
    .doc = "the order of the Taylor series of the exponential or of the solution within a step",
    .min = 1,
    .kind = "taylor_terms"};

/// The order of the reduction, at least 1.
inline constexpr cora::option::Option zonotope_order{
    .doc = "the order a set is reduced to: at most zonotope_order * n generators",
    .min = 1,
    .kind = "zonotope_order"};

/// The tensor order, 2 or 3.
inline constexpr cora::option::Option tensor_order{
    .doc =
        "the order of the Taylor expansion whose remainder bounds the linearization error: 2 or 3",
    .min = 2,
    .max = 3,
    .kind = "tensor_order"};

/// The order of the set the Hessian maps.
inline constexpr cora::option::Option error_order{
    .doc = "the order of the set that the Hessian maps; needed at tensor_order 3",
    .example = "10",
    .kind = "error_order"};

/// The order of the set of the error.
inline constexpr cora::option::Option intermediate_order{
    .doc = "the order of the set of the error; needed at tensor_order 3",
    .example = "10",
    .kind = "intermediate_order"};

/// The tolerance of the Krylov error bound, nonnegative and finite.
inline constexpr cora::option::Option krylov_error{
    .doc = "the tolerance of the error bound of a window of a Krylov subspace",
    .min = 0,
    .finite = true,
    .kind = "krylov_error"};

/// The growth of a Krylov subspace, at least 1.
inline constexpr cora::option::Option krylov_step{
    .doc = "how much the order of a Krylov subspace grows per try",
    .min = 1,
    .kind = "krylov_step"};

/// The bound of the loops, at least 1.
inline constexpr cora::option::Option fuel{
    .doc = "the bound of every loop that has no other end", .min = 1, .kind = "fuel"};

/// The enclosure methods of a guard, at least one.
inline constexpr cora::option::Option enclose{
    .doc = "the bases that enclose a guard intersection: box, pca or flow; several give a zonotope "
           "bundle",
    .min_size = 1,
    .kind = "enclose"};

/// The Fourier-Motzkin passes, at least 0.
inline constexpr cora::option::Option fm_passes{
    .doc = "the Fourier-Motzkin passes that box a cut", .min = 0, .kind = "fm_passes"};

/// The terms kept as a matrix zonotope, at least 2.
inline constexpr cora::option::Option intermediate_terms{
    .doc = "the terms of the series of the exponential kept as a matrix zonotope",
    .min = 2,
    .kind = "intermediate_terms"};

/// The most iterations, at least 1.
inline constexpr cora::option::Option max_iterations{
    .doc = "the most Levenberg-Marquardt steps", .min = 1, .kind = "max_iterations"};


// The rules across options ------------------------------------------------------------------------

/// The rules across the common options: each applies to an algorithm that has all its options.
inline constexpr cora::option::Rule rules[] = {
    cora::option::requires_when(tensor_order == 3, {error_order, intermediate_order}, 2)};

} // namespace cora::dynamics::alg::options

// ---------------------------------------  END OF CODE  ---------------------------------------- //
