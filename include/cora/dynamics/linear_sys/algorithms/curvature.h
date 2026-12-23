// curvature - how the sound steps bound what the flow of a step leaves its chord by
//
// The option `curvature` of the sound steps of a linear system x' = A x + u. Between the ends of a
// step the flow leaves the line that joins them by F_t x + G_t u, and F_t = G_t A, so the same
// vector is G_t (A x + u). matrix bounds the two terms one by one; speed bounds G_t times the speed
// A x + u, which is tighter near an equilibrium, where A x and u cancel, and needs one more dense
// product per step. Both are proven: the theorems of CORALean on the sound steps hold for either.
// automatic (default) is tuning: it picks by the problem, never by the backend, speed for a system
// with a constant input and matrix without one. The sets at the ends of the steps do not depend on
// the choice.
//
// See also: standard.h
//
// References: none (an option of the algorithm, not a method)

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the choices of an option of reach that CORA does not have
// CORALean: ContDynamics/LinearSys/Definitions/VerifyZonoCurvature.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora::dynamics::alg {
/// The curvature of a sound step: automatic (default; "auto" in Python), speed for a system with a
/// constant input, else matrix; matrix, F x and G u one by one; speed, G times A x + u.
enum class Curvature {
    /// The speed for a system with a constant input, else the matrix (tuning: both are proven).
    automatic,
    /// The correction matrices of the state and of the input, bounded one by one.
    matrix,
    /// The correction matrix of the input times the speed A x + u.
    speed,
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
