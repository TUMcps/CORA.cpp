// affine - the interval as affine models
//
// Each coordinate of a bounded interval as a model of order 1 over one variable of its own
// (Taylm::affine): affine arithmetic.
//
// Syntax:
//           std::vector<Taylm> x = I.affine();
//           std::vector<Taylm> x = I.affine(name);
//           std::vector<Taylm> x = I.affine(name, opt_method);
//           std::vector<Taylm> x = I.affine(name, opt_method, eps);
//           std::vector<Taylm> x = I.affine(name, opt_method, eps, tolerance);
//
// Inputs:
//           I - a bounded interval, not a batch
//           name - the variables' name, optional; refused: the models do not name their variables
//           opt_method - the method of the bounds, optional (only "int" is accepted here):
//             "int" (default)   the monomial bounds
//             "bnb"             refused: the models keep no method, call T.interval(method, eps)
//             "bnbAdv"          refused likewise
//           eps - the precision of "bnb" and "bnbAdv", optional; refused
//           tolerance - the size below which a coefficient moves to the remainder, optional;
//             refused: every coefficient stays
//
// Outputs:
//           x - one model per coordinate
//
// Guarantee: outer
//
// See also: Taylm::affine

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/affine.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"

#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if an option of Interval::affine is unknown or one that the models do not have.
void aux_check_options(const std::optional<std::string> &name, const std::string &opt_method,
                       const std::optional<double> &eps, const Tol &tolerance) {
    if (!(opt_method == "int" || opt_method == "bnb" || opt_method == "bnbAdv")) {
        CORA_FAIL(Error::wrong_value,
                  "opt_method is 'int', 'bnb' or 'bnbAdv', got '" + opt_method + "'");
    }
    const char *missing = name                  ? "name"
                          : opt_method != "int" ? "opt_method other than 'int'"
                          : eps                 ? "eps"
                          : tolerance           ? "tolerance"
                                                : nullptr;
    if (missing) {
        CORA_FAIL(Error::not_supported,
                  std::string("the models do not have the option ") + missing);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Taylm> Interval::affine(const std::optional<std::string> &name,
                                    const std::string &opt_method, std::optional<double> eps,
                                    Tol tolerance) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_options(name, opt_method, eps, tolerance);
    }

    // 1. Taylm::affine checks the bounds
    checks.hand_over();
    // 2. the models of this interval
    return Taylm::affine(*this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
