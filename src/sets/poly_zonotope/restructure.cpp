// restructure - a polynomial zonotope without independent generators that contains the set
//
// Without a method the independent generators are boxed into one generator per coordinate, the sum
// of their magnitudes added from the last generator to the first. Every dependent generator is
// kept. The boxes are made dependent: each gets a factor of its own with a fresh identifier above
// those of the set, as does a zero generator per coordinate (the empty error box of the rounding).
// So the result has the h dependent generators and 2 n new ones, and no independent generators.
//
// With a method the caller chooses what is removed and how its zonotope enclosure is reduced. A new
// factor has an identifier above those of the set, a kept one keeps its identifier.
//
// Syntax:
//           S = pZ.restructure();
//           S = pZ.restructure(method, order);
//           S = pZ.restructure(method, order, gen_order);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           method - any string of a family followed by the capitalised name of a method of
//             Zonotope::reduce, own ones included (cora::help("register")), e.g. "reducePca".
//             The families: "zonotope" (the reduced zonotope enclosure, every generator on a
//             factor of its own), "reduce" (factors, then generators of the smallest size go),
//             "reduceFull" (of the factors and the independent generators those of largest volume
//             stay factors), "reducePart" (independent generators become factors as far as the
//             order allows, some may stay) and "reduceDI" (they all become factors, then factors
//             and generators go); optional
//           order - the largest number of factors per dimension, for "zonotope..." the zonotope
//             order; at least 1 (Error::wrong_value otherwise)
//           gen_order - the largest number of generators per dimension, for the families "reduce"
//             and "reduceDI"; at least 1; optional, default infinity
//
// Outputs:
//           S - a polynomial zonotope that contains the set; without a method the dependent
//             generators (h + 2 n, n)
//
// Guarantee: outer
//
// See also: reduce, no_indep

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       23-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/restructure.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/methods.h"
#include "sets/poly_zonotope/private/priv.h"
#include "sets/poly_zonotope/private/priv_restructure.h"

#include <cctype>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>


namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The radius of the independent part, the sum from the last generator to the first.
Tensor aux_radius(const Tensor &c, const Tensor &GI) {
    Tensor radius = c.zeros_like();
    for (int64_t j = GI.shape()[0]; j-- > 0;) {
        radius = GI.slice(-2, j, j + 1).squeeze(-2).abs() + radius;
    }
    return radius;
}


// Methods -----------------------------------------------------------------------------------------

/// The family of a method ("reduceFull", ...) and the name of its reduction.
std::pair<std::string, std::string> aux_method(const std::string &method) {
    for (const std::string family :
         {"zonotope", "reduceFull", "reducePart", "reduceDI", "reduce"}) {
        if (method.size() > family.size() && method.compare(0, family.size(), family) == 0) {
            std::string name = method.substr(family.size());
            name[0] = char(std::tolower(static_cast<unsigned char>(name[0])));
            return {family, name};
        }
    }
    CORA_FAIL(Error::wrong_value,
              "the method must be 'zonotope', 'reduceFull', 'reducePart', 'reduceDI' or 'reduce' "
              "followed by a reduction method, got '" +
                  method + "'");
}

/// Raises if the method or the orders of a restructuring are wrong.
void aux_check_inputs(const std::string &method, double order, double gen_order) {
    methods::zonotope_reduce().require(aux_method(method).second);
    if (!(order >= 1) || !(gen_order >= 1)) {
        CORA_FAIL(Error::wrong_value, "the orders must be at least 1, got " +
                                          std::to_string(order) + " and " +
                                          std::to_string(gen_order));
    }
}

/// The restructuring of the family of the method.
PolyZonotope aux_restructure(const PolyZonotope &S, const std::string &method, double order,
                             double gen_order) {
    const auto [family, name] = aux_method(method);
    if (family == "zonotope") {
        return priv_restructure_zono(S, name, order);
    }
    if (family == "reduceFull") {
        return priv_restructure_reduce_full(S, name, order);
    }
    if (family == "reducePart") {
        return priv_restructure_reduce_part(S, name, order);
    }
    if (family == "reduceDI") {
        return priv_restructure_reduce_di(S, name, order, gen_order);
    }
    return priv_restructure_reduce(S, name, order, gen_order);
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::restructure() const {
    // check inputs
    InputChecks checks;

    // 1. the boxes and the zero columns of the error box, each on a factor of its own
    const int64_t n = dim(), k = 2 * n;
    // 2. the radius of the independent part
    const Tensor radius = aux_radius(c_, GI_);
    // 3. fresh identifiers above those of the set
    std::vector<int64_t> id = priv_append_fresh_ids(id_, k);
    // 4. one unit exponent column per new factor
    Exponents E = priv_padded_exponents(E_, id_.size(), k);
    // 5. the boxes as diagonal generators, then the zero columns of the empty error box
    PolyZonotope out(c_,
                     Tensor::concat({G_, radius.expand_dims(-1).diag(), c_.zeros_like({n, n})}, -2),
                     GI_.zeros_like({0, n}), std::move(E), std::move(id), detail::Verbatim{});
    // 6. with the shape of the elements
    return with_shape_of(std::move(out), *this);
}

PolyZonotope PolyZonotope::restructure(const std::string &method, double order,
                                       double gen_order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, order, gen_order);
    }

    // 1. the restructuring of the family of the method
    return with_shape_of(aux_restructure(*this, method, order, gen_order), *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
