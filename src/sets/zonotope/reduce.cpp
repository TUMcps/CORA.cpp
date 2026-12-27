// reduce - fewer generators for a zonotope, by Girard's method or a method by name
//
// The generators that cost the most to box stay, by the metric ||g||_1 - ||g||_inf (zero on an
// axis-aligned one); the others are replaced by the box that encloses them. The result contains the
// zonotope and has at most order * n generators (n the dimension). A batch reduces member by
// member. With a method, the reduction of that name: "girard", "pca", "combastel", "methA",
// "methB", "methC", "methF", "redistribute", "cluster", "scott", "valero", "scale" or
// "scaleHausdorff" (see the reduce_<name> functions; a prefix "approxdep_" is ignored), "adaptive"
// with a share of the box instead of the order, or a method of reduce_min_sub. The methods that
// take other arguments or give several zonotopes are functions: reduce_idx and reduce_meth_e. A
// method does not reduce a batch.
//
// Syntax:
//           Zred = Z.reduce();
//           Zred = Z.reduce(order);
//           Zred = Z.reduce(method);
//           Zred = Z.reduce(method, order);
//           Zred = Z.reduce(method, order, filter_length1);
//           Zred = Z.reduce(method, order, filter_length1, filter_length2);
//           Zred = Z.reduce(method, order, filter_length1, filter_length2, option);
//
// Inputs:
//           Z - a zonotope of dimension n
//           order - the largest number of generators per dimension, at least 1; optional, default
//             1; for the method "adaptive" the share of the norm of the box that the Hausdorff
//             distance may reach (diag_percent of reduce_adaptive)
//           method - the reduction method; optional, default "girard"; "approxdep_" is ignored:
//             "girard" (default)  Girard's method, the one of reduce(order)
//             "pca"               all but n (order - 1) generators as a box in principal axes
//             "combastel"         the shortest generators become a box
//             "methA"             the box of the n generators of least volume
//             "methB"             as methA among the filter_length1 longest
//             "methC"             as methA on the normalized generators
//             "methF"             the parallelotope from merging correlated generators
//             "redistribute"      the removed generators are added to the kept ones
//             "cluster"           the generators clustered by direction
//             "scott"             the cheapest generators in volume are merged
//             "valero"            the shortest generators are absorbed in n independent ones
//             "scale"             Girard's template scaled by a linear program
//             "scaleHausdorff"    the same for the least Hausdorff distance
//             "adaptive"          as many generators boxed as the share `order` allows
//             "minVolume"         generators removed one by one and the others rescaled for the
//                                 least volume
//             "VSF"               the same by the volume scaling factor
//             "TSF"               the same by the total scaling factor
//             "shortestGenVol"    the shortest generator goes, the least volume
//             "shortestGenTSF"    the shortest generator goes, the least total scaling
//             "scalingDet"        the same by the determinants
//           filter_length1 - the length of the first filter (methB, methC); optional
//           filter_length2 - the length of the second filter (methC); optional
//           option - the cluster method (cluster), only 1 is supported; optional, default 1
//
// Outputs:
//           Zred - a zonotope that contains Z; Z itself if it has few enough generators
//
// Guarantee: outer
//
// See also: interval, plus
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.
//    [2] A.-K. Kopetzki, B. Schurmann, M. Althoff. "Methods for order reduction of zonotopes", CDC
//        2017.
//    [3] C. Combastel. "A state bounding observer based on zonotopes", ECC 2003.
//    [4] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.
//    [5] M. Wetzlinger, A. Kulmburg, M. Althoff. "Adaptive parameter tuning for reachability
//        analysis of nonlinear systems", HSCC 2021.
//    [6] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   17-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/reduce.m
// CORA: contSet/@zonotope/private/priv_reduceGirard.m
// CORA: matrixSet/@matZonotope/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reduce are wrong.
void aux_check_inputs(const Zonotope &self, int order) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the zonotope order must be at least 1, got " + std::to_string(order));
    }
    // a matrix zonotope as its stacked matrices, back column by column
    const bool reduced = self.nr_generators() > order * self.dim();
    if (self.elem_rank() == 2 && reduced && self.center().ndim() != 2) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single set, not a batch"));
    }
}


// Names -------------------------------------------------------------------------------------------

/// The name without the prefix "approxdep_".
std::string aux_bare_name(const std::string &method) {
    const std::string prefix = "approxdep_";
    return method.compare(0, prefix.size(), prefix) == 0 ? method.substr(prefix.size()) : method;
}

/// The names of the methods of reduce_min_sub.
bool aux_is_min_sub(const std::string &name) {
    return name == "minVolume" || name == "VSF" || name == "TSF" || name == "shortestGenVol" ||
           name == "shortestGenTSF" || name == "scalingDet";
}

/// The reduction of the zonotope by the method of that name with a whole number as the order.
Zonotope aux_reduce_by_name(const Zonotope &Z, const std::string &name, int order,
                            std::optional<int> filter_length1, std::optional<int> filter_length2,
                            int option) {
    // one case per method, the last is scale
    if (name == "girard") {
        return Z.reduce(order);
    }
    if (name == "pca") {
        return Z.reduce_pca(order);
    }
    if (name == "combastel") {
        return Z.reduce_combastel(order);
    }
    if (name == "methA") {
        return Z.reduce_meth_a(order);
    }
    if (name == "methB") {
        return Z.reduce_meth_b(order, filter_length1);
    }
    // the methods that take filter lengths
    if (name == "methC") {
        return Z.reduce_meth_c(order, filter_length1, filter_length2);
    }
    if (name == "methF") {
        return Z.reduce_meth_f();
    }
    if (name == "redistribute") {
        return Z.reduce_redistribute(order);
    }
    if (name == "cluster") {
        return Z.reduce_cluster(order, option);
    }
    if (name == "scott") {
        return Z.reduce_scott(order);
    }
    if (name == "valero") {
        return Z.reduce_valero(order);
    }
    if (name == "scaleHausdorff") {
        return Z.reduce_scale_hausdorff(order).first;
    }
    return Z.reduce_scale(order);
}

/// Raises if the name is no reduction method, or one that a string cannot call.
void aux_check_name(const std::string &name) {
    if (name == "idx" || name == "methE") {
        CORA_FAIL(Error::wrong_value, "the method '" + name + "' has other arguments: use " +
                                          (name == "idx" ? "reduce_idx" : "reduce_meth_e"));
    }
    if (name == "constOpt" || name == "sadraddini" || name == "adaptive-penven") {
        CORA_FAIL(Error::not_supported, "the reduction method '" + name +
                                            "' is not ported; use 'scale' or 'scaleHausdorff'");
    }
    static const char *const known[] = {"girard", "pca",   "combastel",      "methA",   "methB",
                                        "methC",  "methF", "redistribute",   "cluster", "scott",
                                        "valero", "scale", "scaleHausdorff", "adaptive"};
    if (!aux_is_min_sub(name) && std::none_of(std::begin(known), std::end(known),
                                              [&](const char *k) { return name == k; })) {
        CORA_FAIL(Error::wrong_value,
                  "unknown reduction method '" + name +
                      "'; use girard, pca, combastel, methA, methB, methC, methF, redistribute, "
                      "cluster, scott, valero, scale, scaleHausdorff, adaptive, minVolume, VSF, "
                      "TSF, shortestGenVol, shortestGenTSF or scalingDet");
    }
}

/// Raises if the order is no whole number of generators per dimension.
void aux_check_order(const std::string &name, double order) {
    const bool whole = order >= 1 && order == std::floor(order) && order <= 1e9;
    if (name != "adaptive" && !aux_is_min_sub(name) && !whole) {
        CORA_FAIL(Error::wrong_value,
                  "the zonotope order must be a whole number >= 1, got " + std::to_string(order));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::reduce(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, order);
    }

    // 1. dimension, and number of generators
    const int64_t n = dim(), m = nr_generators();
    // 2. few generators: nothing to reduce
    if (m <= order * n) {
        return *this;
    }
    // 3. the longest generators stay and the rest becomes a box
    if (elem_rank_ == 1) {
        return {c_, priv_girard_generators(G_, order * n - n)};
    }
    // 4. a matrix zonotope as its stacked matrices
    const Zonotope Z = stacked().reduce(order);
    // 5. sizes of the matrices
    const int64_t rows = c_.size(-2), cols = c_.size(-1), h = Z.nr_generators();
    // 6. back to matrices, column by column
    return matrix(Z.center().reshape({cols, rows}).matrix_transpose(),
                  Z.generators().reshape({h, cols, rows}).matrix_transpose());
}

Zonotope Zonotope::reduce(const std::string &method, double order,
                          std::optional<int> filter_length1, std::optional<int> filter_length2,
                          int option) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_name(aux_bare_name(method));
        aux_check_order(aux_bare_name(method), order);
    }

    // 1. the name without the prefix
    const std::string name = aux_bare_name(method);
    // 2. a share of the box instead of an order
    if (name == "adaptive") {
        return reduce_adaptive(order);
    }
    // 3. generators removed one by one, to an order that may be a fraction
    if (aux_is_min_sub(name)) {
        return reduce_min_sub(name, order).first;
    }
    // 4. the method of that name
    return aux_reduce_by_name(*this, name, int(order), filter_length1, filter_length2, option);
}

Set Zonotope::reduce_impl(int order) const { return reduce(order); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
