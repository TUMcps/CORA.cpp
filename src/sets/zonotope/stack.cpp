// stack - zonotopes of one dimension as one batch
//
// The generator counts may differ.
//
// Syntax:
//           Z = Zonotope::stack({Z1, Z2});
//
// Inputs:
//           Zs - the zonotopes, of one dimension n and one batch shape
//
// Outputs:
//           Z - the zonotope whose first batch axis indexes Zs, in order
//
// See also: plus, Interval::stack

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA.cpp only: batching, MATLAB CORA has no batch of sets

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// G with zero generators appended up to m, along the generator axis.
Tensor aux_pad_generators(const Tensor &G, int64_t m, int axis) {
    std::vector<int64_t> shape = G.shape();
    const int64_t missing = m - shape[axis];
    if (missing == 0) {
        return G;
    }
    shape[axis] = missing;
    return Tensor::concat({G, G.zeros_like(shape)}, axis);
}


// Steps -------------------------------------------------------------------------------------------

/// The most generators of a member.
int64_t aux_most_generators(const std::vector<Zonotope> &Zs) {
    int64_t m = 0;
    for (const Zonotope &Z : Zs) {
        m = std::max(m, Z.nr_generators());
    }
    return m;
}

/// The identifiers of the stacked set: generator k keeps one that every member with a generator k
/// has; the padding of the others is zero.
Zonotope aux_stacked_ids(const Zonotope &S, const std::vector<Zonotope> &Zs) {
    const auto tied = [](const Zonotope &Z) { return Z.has_ids(); };
    if (!std::any_of(Zs.begin(), Zs.end(), tied)) {
        return S;
    }
    IdList id(static_cast<std::size_t>(S.nr_generators()));
    for (std::size_t k = 0; k < id.size(); ++k) {
        bool common = true;
        for (const Zonotope &Z : Zs) {
            if (int64_t(k) >= Z.nr_generators()) {
                continue;
            }
            common = common && Z.has_ids() && (!id[k] || *id[k] == Z.ids()[k]);
            if (common) {
                id[k] = Z.ids()[k];
            }
        }
        if (!common) {
            id[k].reset();
        }
    }
    return priv_set_ids(S, id);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::stack are wrong.
void aux_check_inputs(const std::vector<Zonotope> &Zs) {
    if (!(!Zs.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("give at least one zonotope"));
    }
    for (const Zonotope &Z : Zs) {
        if (!(Z.center().shape() == Zs[0].center().shape())) {
            CORA_FAIL(Error::dimension_mismatch,
                      "the zonotopes must have one dimension and batch shape, got the "
                      "centers " +
                          shape_text(Zs[0].center().shape()) + " and " +
                          shape_text(Z.center().shape()));
        }
    }
    for (const Zonotope &Z : Zs) {
        if (!(Z.elem_rank() == Zs[0].elem_rank())) {
            CORA_FAIL(Error::dimension_mismatch,
                      std::string("the zonotopes differ in element rank"));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::stack(const std::vector<Zonotope> &Zs) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Zs);
    }

    // 1. every member is padded on the generator axis
    const int axis = int(Zs[0].center().ndim() - Zs[0].elem_rank());
    // 2. to the most generators
    const int64_t m = aux_most_generators(Zs);
    // 3. centers and padded generators of the members
    std::vector<Tensor> cs, Gs;
    // 4. collect them
    for (const Zonotope &Z : Zs) {
        cs.push_back(Z.center());
        Gs.push_back(aux_pad_generators(Z.generators(), m, axis));
    }
    // 5. vectors or matrices: the new batch axis comes first
    const Zonotope S = Zs[0].elem_rank() == 1 ? Zonotope(Tensor::stack(cs), Tensor::stack(Gs))
                                              : matrix(Tensor::stack(cs), Tensor::stack(Gs));
    // 6. the identifiers that the batch has in common
    return aux_stacked_ids(S, Zs);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
