// from_zonotope - the from_zonotope of Taylm
//
// Syntax:
//           res = Taylm::from_zonotope(Z);
//           res = Taylm::from_zonotope(Z, max_order);
//
// Inputs:
//           Z - a Zonotope
//           max_order - a int
//
// Outputs:
//           res - a std::vector<Taylm>
//
// See also: taylm

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Taylm, split from taylm.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/taylm/private/priv_check_order.h"
#include "cont_set/taylm/private/priv_unit.h"
#include "cora/cont_set/taylm/taylm.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Taylm::from_zonotope are wrong.
void aux_check_inputs(const Zonotope &Z) {
    if (!(Z.center().ndim() == 1))
        CORA_FAIL(Error::wrong_value,
                  std::string("Taylm::from_zonotope: the zonotope must not be a batch"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Taylm> Taylm::from_zonotope(const Zonotope &Z, int max_order) {
    // check inputs
    InputChecks checks;

    priv_check_order(max_order, "Taylm::from_zonotope");

    if (checks.on()) aux_check_inputs(Z);

    // one variable per generator, shared by all coordinates
    const std::vector<double> c = Z.center().data(), G = Z.generators().matrix_transpose().data();
    const int64_t n = Z.dim(), p = Z.nr_generators();
    std::vector<Taylm> out;
    for (int64_t i = 0; i < n; ++i) {
        Taylm t(p, max_order);
        if (c[std::size_t(i)] != 0.0) t.terms_[Monomial(std::size_t(p), 0)] = c[std::size_t(i)];
        for (int64_t j = 0; j < p; ++j)
            if (G[std::size_t(i * p + j)] != 0.0)
                t.terms_[priv_unit(p, j)] = G[std::size_t(i * p + j)];
        out.push_back(std::move(t));
    }
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
