// representsa - whether a spectrahedral shadow is a set of a simpler kind
//
// The empty set by a feasibility program; the origin and a point by the support function of the
// axes; the whole space by the box. tol is the distance, by default the accuracy of the solver.
// While the programs are checked (linprog_checked) and the inequality is linear rows alone, true is
// proved.
//
// Syntax:
//           bool res = S.representsa(type);
//           bool res = S.representsa(type, tol);
//
// Inputs:
//           S - a spectrahedral shadow
//           type - "emptySet", "origin", "point" or "fullspace"
//           tol - the tolerance; optional
//
// Outputs:
//           res - whether S is of that kind
//
// See also: spectra_shadow

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv_exact_shadow.h"
#include "sets/spectra_shadow/private/priv_program.h"

#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether every point of S is within tol of p in each coordinate.
bool aux_is_point(const SpectraShadow &S, const std::vector<double> &p, double tol) {
    for (std::size_t i = 0; i < p.size(); ++i) {
        for (const double sign : {1.0, -1.0}) {
            std::vector<double> e(p.size(), 0.0);
            e[i] = sign;
            if (!(std::abs(priv_support(S, e).value - sign * p[i]) <= tol)) {
                return false;
            }
        }
    }
    return true;
}

/// Whether S is the empty set, the origin or a point.
bool aux_is_kind(const SpectraShadow &S, const std::string &type, double tol) {
    // a point of the set, none if it is empty
    const std::optional<std::vector<double>> beta = priv_feasible(S);
    if (type == "emptySet" || !beta) {
        return type == "emptySet" && !beta;
    }
    // no point of the set is away from the origin, or from that point
    const std::vector<double> p =
        type == "origin" ? std::vector<double>(std::size_t(S.dim()), 0.0) : priv_point(S, *beta);
    // checked, by linear rows alone: only with a proof
    if (linprog_checked() && S.num_generators() > 0) {
        const ShadowRows rows = priv_shadow_rows(S.A());
        if (rows.linear) {
            return priv_shadow_point(S, rows, *beta, p, tol);
        }
    }
    return aux_is_point(S, p, tol);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless the kind is one that CORA tests for a spectrahedral shadow.
void aux_check_type(const std::string &type) {
    if (type != "emptySet" && type != "origin" && type != "point" && type != "fullspace") {
        CORA_FAIL(Error::not_supported, "SpectraShadow.representsa knows 'emptySet', 'origin', "
                                        "'point' and 'fullspace', not '" +
                                            type + "'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool SpectraShadow::representsa_impl(const std::string &type, Tol tol_arg) const {
    // 1. the kinds that CORA knows for this class
    aux_check_type(type);
    // 2. the whole space: no side of the box is finite
    if (type == "fullspace") {
        return interval().representsa("fullspace", tol_arg);
    }
    // 3. the empty set, a point or the origin
    return aux_is_kind(*this, type, tol_arg ? *tol_arg : numerics::kSemidefAccept);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
