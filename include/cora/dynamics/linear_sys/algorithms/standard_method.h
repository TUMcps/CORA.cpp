// standard_method - the steps of the algorithm Standard: automatic, sound or cora
//
// The option `method` of Standard: sound includes every rounding error in the sets (a certificate
// holds for the lean backend only), cora is the recurrence of CORA without the rounding errors, and
// automatic (default) takes sound for the data of the lean backend and cora for all others.
//
// See also: standard.h, linear_step.h
//
// References: none (an option of the algorithm, not a method)

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the choices of an option of reach that CORA does not have

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora::dynamics::alg {
/// The steps of Standard: automatic (default; "auto" in Python), sound on the lean backend and cora
/// elsewhere; sound, every rounding error included; cora, the recurrence of CORA without them.
enum class StandardMethod {
    /// The sound steps for the data of the lean backend, else those of CORA.
    automatic,
    /// The steps that include every rounding error, proven in CORALean.
    sound,
    /// The recurrence of CORA with e^{A dt}, without the rounding errors.
    cora,
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
