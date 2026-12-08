// priv_check_members - what is wrong with the members of a bundle or with its operands
//
// Syntax:
//           priv_check_members(zonotopes);
//           priv_check_operand(bundle, n, like, "intersect");
//
// Inputs:
//           zonotopes - the members
//           bundle, n, like - a bundle, and the dimension and a tensor of the batch shape of the
//             other operand
//
// See also: ZonoBundle::ZonoBundle

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      01-December-2026 (Tobias Ladner)

// CORA.cpp only: the checks of zonoBundle.m (aux_checkInputArgs) and of the operations on bundles

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zono_bundle/private/priv.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The batch dimensions of a tensor (..., r, c).
std::vector<int64_t> aux_batch(const Tensor &t) {
    const std::vector<int64_t> shape = t.shape();
    return {shape.begin(), shape.end() - 2};
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_check_members(const std::vector<Zonotope> &zonotopes) {
    const auto fail = [](const std::string &text) {
        CORA_FAIL(Error::wrong_input_in_constructor, "ZonoBundle: " + text);
    };
    if (zonotopes.empty()) {
        return fail("the list of zonotopes must not be empty");
    }
    // every member must share the first one's dimension and batch shape
    const Zonotope &first = zonotopes.front();
    for (const Zonotope &Z : zonotopes) {
        if (Z.dim() != first.dim()) {
            return fail("Zonotopes have to be embedded in the same affine space.");
        }
        if (aux_batch(Z.center().expand_dims(-1)) != aux_batch(first.center().expand_dims(-1))) {
            return fail("the zonotopes must have one batch shape, got " +
                        shape_text(aux_batch(Z.center().expand_dims(-1))) + " and " +
                        shape_text(aux_batch(first.center().expand_dims(-1))));
        }
    }
}

void priv_check_operand(const ZonoBundle &bundle, int64_t n, const Tensor &like, const char *who,
                        bool same_dimension) {
    // the dimension first, then the batch shape
    const std::string name(who);
    if (same_dimension && n != bundle.dim()) {
        CORA_FAIL(Error::dimension_mismatch, name + ": the sets differ in dimension, " +
                                                 std::to_string(bundle.dim()) + " and " +
                                                 std::to_string(n));
    }
    if (aux_batch(like) != aux_batch((bundle.zonotopes().front()).center().expand_dims(-1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  name + ": the sets must have the same batch shape, got " +
                      shape_text(aux_batch((bundle.zonotopes().front()).center().expand_dims(-1))) +
                      " and " + shape_text(aux_batch(like)));
    }
}

void priv_check_batch(const Tensor &like, const char *who) {
    if (like.ndim() == 2) {
        return;
    }
    CORA_FAIL(Error::not_supported, std::string(who) +
                                        ": a linear program per set: it supports a single "
                                        "set, not a batch");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
