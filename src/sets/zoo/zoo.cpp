// zoo - the zoos of the coordinates of an interval
//
//           x = f(a), f(a) in E_1(a) and ... and f(a) in E_q(a), a in [-1, 1]^n
//
// Coordinate i of the interval is held by every named method: "interval" by its bounds,
// "taylm(...)" by the Taylor model of its center and its radius times the variable a_i,
// "affine(...)" by the same model of order 1. The models keep every monomial, however small its
// coefficient.
//
// Syntax:
//           x = Zoo::from_interval(I, methods);
//           x = Zoo::from_interval(I, methods, max_order);
//           x = Zoo::from_interval(I, methods, max_order, eps);
//
// Inputs:
//           I - a bounded interval of dimension n, not empty and not a batch (Error::wrong_value)
//           methods - the members, at least one, each at most once (Error::wrong_value):
//             "interval"          the interval
//             "taylm(int)"        a Taylor model, its range by the bounds of its monomials
//             "taylm(bnb)"        by branch and bound
//             "taylm(bnbAdv)"     by branch and bound on re-expanded models
//             "taylm(linQuad)"    by the dominance of the linear and the quadratic part
//             "affine(int)"       a Taylor model of order 1, its range as for "taylm(int)"
//             "affine(bnb)"       as for "taylm(bnb)"
//             "affine(bnbAdv)"    as for "taylm(bnbAdv)"
//           max_order - the degree of the models, at least 1 (Error::wrong_value); default: 6
//           eps - the precision of the bounds that search, positive; default: 1e-3
//
// Outputs:
//           x - one zoo per coordinate of I, over the same n variables
//
// Guarantee: exact
//
// See also: evaluate, interval, Taylm::from_interval
//
// References:
//    [1] M. Althoff, D. Grebenyuk, N. Kochdumper. "Implementation of Taylor models in CORA 2018",
//        ARCH18.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@zoo/zoo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zoo/zoo.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_check_order.h"
#include "sets/zoo/private/priv_members.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The names of the methods.
constexpr std::array<std::string_view, 8> kMethods = {
    "affine(bnb)", "affine(bnbAdv)", "affine(int)", "interval",
    "taylm(bnb)",  "taylm(bnbAdv)",  "taylm(int)",  "taylm(linQuad)"};

/// Coordinate i of the interval by the method.
Zoo::Member aux_member(const std::string &method, const Interval &I,
                       const std::vector<Taylm> &models, const std::vector<Taylm> &affine,
                       std::size_t i) {
    if (method == "interval") {
        return {method, I.project({int64_t(i)}).as<Interval>()};
    }
    return {method, method.rfind("affine", 0) == 0 ? affine[i] : models[i]};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zoo::from_interval are wrong.
void aux_check_inputs(const Interval &I, const std::vector<std::string> &methods, int max_order,
                      double eps) {
    priv_check_order(max_order);
    if (!(I.is_bounded().all() && !I.is_empty() && I.elem_rank() == 1 && I.inf().ndim() == 1)) {
        CORA_FAIL(Error::wrong_value, std::string("the interval must be one bounded interval"));
    }
    if (!(eps > 0.0)) {
        CORA_FAIL(Error::wrong_value, "eps must be positive, got " + std::to_string(eps));
    }
    if (methods.empty()) {
        CORA_FAIL(Error::wrong_value, std::string("at least one method is needed"));
    }
    // the names, each at most once
    for (const std::string &m : methods) {
        if (std::find(kMethods.begin(), kMethods.end(), m) == kMethods.end()) {
            CORA_FAIL(Error::wrong_value,
                      "unknown method '" + m +
                          "'; the methods are 'interval', 'taylm(int)', 'taylm(bnb)', "
                          "'taylm(bnbAdv)', 'taylm(linQuad)', 'affine(int)', 'affine(bnb)' and "
                          "'affine(bnbAdv)'");
        }
        if (std::count(methods.begin(), methods.end(), m) != 1) {
            CORA_FAIL(Error::wrong_value, "the method '" + m + "' is named twice");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Zoo> Zoo::from_interval(const Interval &I, const std::vector<std::string> &methods,
                                    int max_order, double eps) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(I, methods, max_order, eps);
    }

    // 1. the models of the coordinates, shared by the methods that read them differently
    const std::vector<Taylm> models = Taylm::from_interval(I, max_order);
    const std::vector<Taylm> affine = Taylm::affine(I);
    // 2. the methods by their names, so that two zoos list theirs in the same order
    std::vector<std::string> names = methods;
    std::sort(names.begin(), names.end());
    // 3. the zoos
    std::vector<Zoo> out;
    // 4. every coordinate by every method
    for (std::size_t i = 0; i < models.size(); ++i) {
        std::vector<Member> members;
        members.reserve(names.size());
        for (const std::string &name : names) {
            members.push_back(aux_member(name, I, models, affine, i));
        }
        out.push_back(ZooMaker::make(std::move(members), eps));
    }
    // 5. the zoos
    return out;
}

std::vector<std::string> Zoo::methods() const {
    // check inputs
    InputChecks checks;

    // 1. the names
    std::vector<std::string> out;
    out.reserve(members_.size());
    // 2. one per member
    for (const Member &m : members_) {
        out.push_back(m.method);
    }
    // 3. the names
    return out;
}

Zoo Zoo::constant_like(const Interval &I) const {
    // check inputs
    InputChecks checks;

    // 1. the bounds of the range
    const double lo = I.inf().data()[0], hi = I.sup().data()[0];
    // 2. the members
    std::vector<Member> out;
    // 3. an interval as it is, a model without dependency on the variables
    for (const Member &m : members_) {
        if (const auto *t = std::get_if<Taylm>(&m.object)) {
            out.push_back({m.method, Taylm::from_range(lo, hi, t->num_vars(), t->max_order())});
        } else {
            out.push_back({m.method, I});
        }
    }
    // 4. the zoo of the range
    return ZooMaker::make(std::move(out), eps_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
