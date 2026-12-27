// representsa - whether a level set is a set of another class
//
// The set is empty if the interval evaluation of every constraint over R^n shows that it holds
// nowhere, and the whole space if it shows that every constraint holds everywhere. The evaluation
// encloses the values, so that true is certain and false says nothing; an empty set of which only
// one constraint cannot hold answers false too.
//
// Syntax:
//           res = L.representsa(type);
//           res = L.representsa(type, tol);
//
// Inputs:
//           L - a level set of n states
//           type - the class to compare with:
//             "emptySet"       every constraint holds nowhere
//             "fullspace"      every constraint holds everywhere
//             "levelSet"       always
//             "probZonotope"   never
//           tol - checked and unused, optional
//
// Outputs:
//           res - whether the level set is shown to be such a set
//
// See also: fun_han, is_intersecting

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@levelSet/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"

#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// Whether a constraint of values in [lo, hi] holds nowhere.
bool aux_nowhere(CompOp op, double lo, double hi) {
    switch (op) {
    case CompOp::le:
        return lo > 0;
    case CompOp::lt:
        return lo >= 0;
    case CompOp::eq:
        return lo > 0 || hi < 0;
    }
    CORA_FAIL(Error::report_to_dev, "an unknown comparison");
}

/// Whether a constraint of values in [lo, hi] holds everywhere.
bool aux_everywhere(CompOp op, double lo, double hi) {
    switch (op) {
    case CompOp::le:
        return hi <= 0;
    case CompOp::lt:
        return hi < 0;
    case CompOp::eq:
        return lo == 0 && hi == 0;
    }
    CORA_FAIL(Error::report_to_dev, "an unknown comparison");
}

/// The bounds of the constraints over R^n.
CORA_FROM_NUMBERS Interval aux_values(const LevelSet &L) {
    const double inf = std::numeric_limits<double>::infinity();
    const Tensor zero = Tensor::zeros({L.dim()});
    return L.fun_han(Interval(zero - inf, zero + inf));
}

/// Whether every constraint holds nowhere ("emptySet") or everywhere ("fullspace").
bool aux_all(const LevelSet &L, const std::string &type) {
    const Interval values = aux_values(L);
    const std::vector<double> lo = values.inf().data(), hi = values.sup().data();
    for (std::size_t i = 0; i < lo.size(); ++i) {
        const CompOp op = L.comp_ops()[i];
        if (!(type == "emptySet" ? aux_nowhere(op, lo[i], hi[i])
                                 : aux_everywhere(op, lo[i], hi[i]))) {
            return false;
        }
    }
    return true;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the tolerance is negative or the type is not one that a level set answers.
void aux_check_inputs(const std::string &type, const Tol &tol) {
    check_tol(tol);
    if (!(type == "emptySet" || type == "fullspace" || type == "levelSet" ||
          type == "probZonotope")) {
        CORA_FAIL(Error::not_supported,
                  "the comparison of a level set with '" + type + "' is not supported");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool LevelSet::representsa(const std::string &type, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type, tol);
    }

    // 1. the types that need no values
    if (type == "levelSet" || type == "probZonotope") {
        return type == "levelSet";
    }
    // 2. every constraint by its values over R^n
    return aux_all(*this, type);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
