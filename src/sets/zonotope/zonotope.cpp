// zonotope - the constructors of a zonotope, checked
//
//           Z = {c + G b | |b|_inf <= 1}
//
// The center c and the generators G, one per row: G b = sum_i b_i G_i. A matrix zonotope has
// matrices for the center and the generators, and is a set of matrix-shaped points.
//
// Syntax:
//           Zonotope Z(c, G);
//           Zonotope Z(c, G, id);
//           Zonotope A = Zonotope::matrix(M, G);
//           Zonotope Z(I);
//           Zonotope Z(C);
//           Zonotope Z(cZ);
//           Zonotope Z(E);
//           Zonotope Z(P);
//           Zonotope Z(bundle);
//           Zonotope Z(poly);
//           Zonotope Z = Zonotope::origin(n);
//
// Inputs:
//           c - center (batch..., n)
//           G - generators (batch..., h, n), one per row; of a matrix zonotope (batch..., h, r, c)
//           id - one identifier per generator, all different, common to a batch; optional,
//             default: none. Equal identifiers are the same factor (exact_plus)
//           M - center of a matrix zonotope (batch..., r, c)
//           I - an interval of dimension n
//           C - a capsule of dimension n
//           cZ - a constrained zonotope of dimension n; with a method: conversions.cpp
//           E - an ellipsoid of dimension n; with a method: conversions.cpp
//           P - a polytope of dimension n; with a method: conversions.cpp
//           bundle - a zonotope bundle of dimension n
//           poly - a polynomial zonotope of dimension n
//           n - the dimension
//
// Outputs:
//           Z - the zonotope with center c and generators G; the zonotope of I; one that contains
//             the other set; the zonotope {0}
//           A - the matrix zonotope with center M and generators G
//
// See also: generate_random, Interval::Interval

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   01-January-2027
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff, Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@zonotope/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_flat.h"
#include "sets/poly_zonotope/private/priv.h"

#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Whether G (batch..., h, elem...) fits the center c (batch..., elem...).
bool aux_fits(const Shape &c, const Shape &G, int64_t elem_rank) {
    if (G.size() != c.size() + 1 || c.size() < elem_rank) {
        return false;
    }
    const int64_t batch = c.size() - elem_rank;
    for (int64_t i = 0; i < batch; ++i) {
        if (c[i] != G[i]) {
            return false;
        }
    }
    for (int64_t i = batch; i < c.size(); ++i) {
        if (c[i] != G[i + 1]) {
            return false;
        }
    }
    return true;
}

/// Raises if the inputs of Zonotope::Zonotope are wrong.
void aux_check_inputs(const Tensor &c_, const Tensor &G_, int64_t elem_rank_) {
    if (!(c_.defined() && G_.defined())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("the center and the generators must be tensors"));
    }
    if (!(c_.ndim() >= elem_rank_)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the center must be (batch..., elem...) with " + std::to_string(elem_rank_) +
                      " element dims, got the shape " + shape_text(c_.shape()));
    }
    if (!(aux_fits(c_.shape(), G_.shape(), elem_rank_))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the generators must be (batch..., h, elem...) for the center " +
                      shape_text(c_.shape()) + ", one generator per row, got the shape " +
                      shape_text(G_.shape()));
    }
}

/// Raises unless there is one identifier per generator, all different.
void aux_check_ids(const std::vector<int64_t> &id, int64_t h) {
    if (!(int64_t(id.size()) == h)) {
        CORA_FAIL(Error::wrong_input_in_constructor, "one identifier per generator is needed (" +
                                                         std::to_string(h) + "), got " +
                                                         std::to_string(id.size()));
    }
    if (!(std::set<int64_t>(id.begin(), id.end()).size() == id.size())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("the identifiers of the generators must differ"));
    }
}


// Steps -------------------------------------------------------------------------------------------

/// The identifiers of h generators as the set keeps them.
std::shared_ptr<const std::vector<int64_t>> aux_shared_ids(std::vector<int64_t> id, int64_t h) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_ids(id, h);
    }
    // the counter of new identifiers counts on above these
    priv_reserve_ids(id);
    return std::make_shared<const std::vector<int64_t>>(std::move(id));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope::Zonotope(Tensor c, Tensor G) : Zonotope(1, std::move(c), std::move(G)) {}

Zonotope::Zonotope(Tensor c, Tensor G, std::vector<int64_t> id)
    : Zonotope(1, std::move(c), std::move(G)) {
    // 1. the identifiers, checked, one per generator
    id_ = aux_shared_ids(std::move(id), nr_generators());
}

Zonotope Zonotope::matrix(Tensor C, Tensor G) { return {2, std::move(C), std::move(G)}; }

Zonotope Zonotope::tensor(const Tensor &C, const Tensor &G, const Shape &shape,
                          std::vector<int64_t> id) {
    // 1. matrices, or the vectors of the entries, which remember the shape
    Zonotope Z = tensor(C, G, shape);
    // 2. the identifiers, checked as by the constructor
    Z.id_ = aux_shared_ids(std::move(id), Z.nr_generators());
    // 3. the set
    return Z;
}

Zonotope Zonotope::tensor(const Tensor &C, const Tensor &G, const Shape &shape) {
    // 1. matrices have an algebra of their own
    if (shape.size() == 2) {
        return matrix(C, G);
    }
    // 2. the vectors of the entries, which remember the shape
    return with_tensor_shape(Zonotope(priv_flat(C, shape), priv_flat(G, shape)), shape);
}

Zonotope::Zonotope(int64_t elem_rank, Tensor c, Tensor G,
                   std::shared_ptr<const std::vector<int64_t>> id)
    : ContSet(kClassId), c_(std::move(c)), G_(std::move(G)), elem_rank_(elem_rank),
      id_(std::move(id)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c_, G_, elem_rank_);
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
