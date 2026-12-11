// cut_box - how a cut by a polytope guard is boxed: fm, cert or both
//
// The box of a cut of a constrained zonotope: by Fourier-Motzkin passes (fm, the looser box), by
// checked dual solutions of the linear programs that bound the cut (cert, the tight box), or by the
// cut of both.
//
// See also: nondet_guard.h
//
// References: none (an option of the algorithms, not a method)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: the choices of the options of reach, as CORA's strings

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora::dynamics::alg {
/// How a cut by a polytope guard is boxed: by Fourier-Motzkin passes ("fm", the looser box), by
/// checked dual solutions of the linear programs that bound the cut ("cert", the tight box), or by
/// the cut of both ("both").
enum class CutBox {
    /// Cut the box by the forward-mapped set.
    fm,
    /// Cut the box by the certificate.
    cert,
    /// Cut the box by both.
    both,
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
