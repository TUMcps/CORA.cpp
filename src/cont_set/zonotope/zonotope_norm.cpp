// zonotope_norm - the norm of a point with the zonotope (centered at the origin) as unit ball
//
// A linear program; the center of Z is ignored. With a center other than the origin beta is not a
// valid minimizer and a warning says so. Not a batch.
//
// Syntax:
//           s = Z.zonotope_norm(p);   [s, beta] = Z.zonotope_norm_minimizer(p);
//
// Inputs:
//           p - a point (n)
//
// Outputs:
//           s - (): min s with G beta = p, |beta|_inf <= s; infinity if p is outside the span
//           beta - the minimizer (m), an empty (0) if s is infinite
//
// See also: contains, minnorm
//
// References:
//    [1] A. Kulmburg, M. Althoff. "On the co-NP-completeness of the zonotope containment problem",
//        European Journal of Control, 2021.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@zonotope/zonotopeNorm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Why the call is refused, if it is: a batch, or a point that is not a column of the dimension.
Refusal aux_refusal(const Zonotope &Z, const Tensor &p) {
    if (Z.center().ndim() != 1)
        return std::pair{Error::not_supported,
                         std::string("a linear program per zonotope: it supports a single "
                                     "zonotope, not a batch")};
    if (p.shape() != Shape{Z.dim()})
        return std::pair{Error::dimension_mismatch,
                         "the point must be a vector (" + std::to_string(Z.dim()) +
                             "), got the shape " + shape_text(p.shape())};
    return std::nullopt;
}

/// The norm and the minimizer on the host.
ZonotopeNorm aux_solve(const Zonotope &Z, const Tensor &p) {
    return priv_zonotope_norm_minimizer(priv_host_zonotope(Z), p.data());
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Zonotope::zonotope_norm(const Tensor &p) const {
    detail::InputChecks checks; // ---
    const Refusal refusal = aux_refusal(*this, p);
    CORA_CHECK(!refusal, refusal->first, [&] { return "zonotope_norm: " + refusal->second; });
    // end of input checks ---

    return Tensor::like(G_, {aux_solve(*this, p).value}, {});
}

std::pair<Tensor, Tensor> Zonotope::zonotope_norm_minimizer(const Tensor &p) const {
    detail::InputChecks checks; // ---
    const Refusal refusal = aux_refusal(*this, p);
    CORA_CHECK(!refusal, refusal->first,
               [&] { return "zonotope_norm_minimizer: " + refusal->second; });
    // end of input checks ---

    const ZonotopeNorm solution = aux_solve(*this, p);
    const double tol = resolve_tol(Tol{}, c_.dtype());
    if (within_tol(c_.expand_dims(-1), c_.expand_dims(-1).zeros_like(), tol)
            .all(-2)
            .all(-1)
            .item() == 0.0)
        warn("CORA:contSet", "zonotope_norm_minimizer: the minimizer might not be valid as the "
                             "zonotope is not zero-centered");
    // the norm and the minimizing factors
    const int64_t m = int64_t(solution.minimizer.size());
    return {Tensor::like(G_, {solution.value}, {}), Tensor::like(G_, solution.minimizer, {m})};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
