// taylm_interval - the methods of Taylm::interval by name
//
// A method is given the model and the precision eps, and returns the lower and the upper bound.
//
// Syntax:
//           table = methods::taylm_interval();
//
// Outputs:
//           table - the methods of the operation, the default first
//
// See also: cora/global/methods.h
//
// References: none (a table of names; the papers are with the methods it calls)

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@taylm/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/taylm/methods.h"

#include "cora/global/methods.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_opt.h"

#include <array>
#include <string>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Bounds = Methods<std::array<double, 2>(const Taylm &, double)>;

/// The method `refine` of the library; a model without variables or terms has its monomial bounds.
template <class Refine>
Bounds::BuiltIn aux_bounds(const std::string &name, const std::string &description,
                           const Refine &refine) {
    return {name, description, [refine](const Taylm &T, double eps) -> std::array<double, 2> {
                if (T.num_vars() == 0 || T.get_coef().empty()) {
                    return T.bounds();
                }
                return refine(T, eps);
            }};
}

/// Raises if the own method `name` returned no bounds; the refinements are not checked further.
void aux_check_bounds(const std::string &name, const std::array<double, 2> &b, const Taylm & /*T*/,
                      const double & /*eps*/) {
    // a NaN fails the comparison
    priv_require_result(b[0] <= b[1], name, "bounds that are not ordered, or NaN");
}

/// The table with the methods of the library.
Bounds &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Bounds(
        {typeid(Taylm), "Taylm", "interval"},
        {"bounds of a Taylor model",
         "  @cora.register(Taylm.interval, \"monomials\")\n"
         "  def monomials(T): return T.bounds()",
         "  cora::sets::methods::taylm_interval().add(\"name\", f);"},
        {aux_bounds("int", "the bounds of the monomials; the fastest and the loosest",
                    [](const Taylm &T, double /*eps*/) { return T.bounds(); }),
         aux_bounds("bnb", "branch and bound; tight", priv_opt_bnb),
         aux_bounds("bnbAdv", "branch and bound with re-expansion; tighter", priv_opt_bnb_adv),
         aux_bounds("linQuad", "drops parts by their linear and quadratic terms; tight",
                    priv_opt_lin_quad),
         aux_bounds("bernstein", "the Bernstein coefficients; tight for low degrees",
                    [](const Taylm &T, double /*eps*/) { return priv_opt_bernstein(T); })},
        aux_check_bounds);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Bounds &taylm_interval() {
    // 1. made with the methods of the library on the first call
    static Bounds &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
