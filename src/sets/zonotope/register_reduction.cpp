// register_reduction - the order reductions of a zonotope by name
//
// The methods of the library with what each is good for, and the ones a program registers. The
// words tight, loose, fast and slow come from random reachable sets in 2, 4 and 10 dimensions
// reduced to order 2: the mean width over the exact one, and the time.
//
// Syntax:
//           register_reduction(name, f);
//           register_reduction(name, f, doc);
//           register_reduction(name, f, doc, replace);
//           registry = detail::reduction_registry();
//
// Inputs:
//           name - the name of the method: any string of letters, digits, '_', '-' and '.'
//           f - the reduction f(Z, order)
//           doc - its description for help and choices; optional, default: none
//           replace - whether an own method of this name is replaced; optional, default: false
//
// Outputs:
//           registry - the reductions by name
//
// See also: Zonotope::reduce, global/registry.h

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its reductions by fixed strings.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/register_reduction.h"

#include "cora/global/error.h"

#include <string>
#include <typeinfo>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using detail::ReductionArguments;
using detail::ReductionEntry;
using Run = decltype(ReductionEntry::run);


// The methods of the library ----------------------------------------------------------------------

/// What the registry says about itself on the page help("register").
RegistryDoc aux_doc() {
    return {"an order reduction of a zonotope",
            "  @cora.sets.register_reduction(\"my_box\")\n"
            "  def my_box(Z, order): return Z.interval().zonotope()\n"
            "  Zred = Z.reduce(\"my_box\", 1)",
            "  cora::sets::register_reduction(\"my_box\", [](const Zonotope &Z, int) {\n"
            "      return Z.interval().zonotope(); });\n"
            "  Zred = Z.reduce(\"my_box\", 1);"};
}

/// Adds a method of the library; `fraction` if its order may be one.
void aux_add_run(Registry<ReductionEntry> &table, const std::string &name, const std::string &text,
                 Run run, bool fraction = false) {
    table.add_built_in(detail::reduction_owner(), name, {std::move(run), fraction},
                       {text, {}, "", "C++", ""});
}

/// Adds a method of the library that takes the order only.
template <class F>
void aux_add(Registry<ReductionEntry> &table, const std::string &name, const std::string &text,
             F f) {
    aux_add_run(table, name, text,
                [f](const Zonotope &Z, const ReductionArguments &a) { return f(Z, int(a.order)); });
}

/// Adds a method that removes generators one by one, whose order may be a fraction.
void aux_add_min_sub(Registry<ReductionEntry> &table, const std::string &name,
                     const std::string &text) {
    const Run run = [name](const Zonotope &Z, const ReductionArguments &a) {
        return Z.reduce_min_sub(name, a.order).first;
    };
    aux_add_run(table, name, text, run, true);
}

/// Adds the methods that take more than an order, or a share instead of it.
void aux_add_filtered(Registry<ReductionEntry> &table) {
    using Args = ReductionArguments;
    aux_add_run(table, "methB",
                "methA among the filter_length1 longest generators; slow from 10 dimensions",
                [](const Zonotope &Z, const Args &a) {
                    return Z.reduce_meth_b(int(a.order), a.filter_length1);
                });
    aux_add_run(table, "methC",
                "methA on normalized generators, with two filters; slow from 10 dimensions",
                [](const Zonotope &Z, const Args &a) {
                    return Z.reduce_meth_c(int(a.order), a.filter_length1, a.filter_length2);
                });
    aux_add_run(
        table, "cluster",
        "the generators clustered by direction; tight in 2 dimensions, loose above",
        [](const Zonotope &Z, const Args &a) { return Z.reduce_cluster(int(a.order), a.option); });
    // a share of the box
    aux_add_run(
        table, "adaptive",
        "fast; boxes as many generators as the share `order` of the box allows, so the number of "
        "generators is not fixed",
        [](const Zonotope &Z, const Args &a) { return Z.reduce_adaptive(a.order); }, true);
}

/// The registry with the methods of the library.
Registry<ReductionEntry> &aux_filled() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see registry.h
    auto &table = *new Registry<ReductionEntry>("method", "reduction method", aux_doc());
    aux_add(table, "girard", "the fastest; boxes the generators closest to an axis",
            [](const Zonotope &Z, int order) { return Z.reduce(order); });
    aux_add(table, "pca", "fast and tighter than girard; the box lies in principal axes",
            [](const Zonotope &Z, int order) { return Z.reduce_pca(order); });
    aux_add(table, "scott", "fast and tighter than girard; merges the cheapest generators",
            [](const Zonotope &Z, int order) { return Z.reduce_scott(order); });
    aux_add(table, "combastel", "as fast as girard; boxes the shortest generators",
            [](const Zonotope &Z, int order) { return Z.reduce_combastel(order); });
    aux_add(table, "valero", "fast; absorbs the shortest generators in independent ones",
            [](const Zonotope &Z, int order) { return Z.reduce_valero(order); });
    // the ones that search or solve linear programs
    aux_add(table, "scale", "tight; Girard's template scaled by a linear program",
            [](const Zonotope &Z, int order) { return Z.reduce_scale(order); });
    aux_add(table, "scaleHausdorff", "tight and slow; as scale, for the least Hausdorff distance",
            [](const Zonotope &Z, int order) { return Z.reduce_scale_hausdorff(order).first; });
    aux_add(table, "methA", "tight; searches the parallelotope of least volume, up to 4 dimensions",
            [](const Zonotope &Z, int order) { return Z.reduce_meth_a(order); });
    aux_add_filtered(table);
    aux_add(table, "redistribute", "fast and loose; adds the removed generators to the kept ones",
            [](const Zonotope &Z, int order) { return Z.reduce_redistribute(order); });
    aux_add(table, "methF",
            "a parallelotope from merging correlated generators, whatever the order; loose from 4 "
            "dimensions",
            [](const Zonotope &Z, int /*order*/) { return Z.reduce_meth_f(); });
    // the ones that remove generators one by one
    aux_add_min_sub(table, "minVolume",
                    "the tightest; generators removed one by one for the least volume, very slow "
                    "from 4 dimensions");
    aux_add_min_sub(table, "VSF", "as minVolume, by the volume scaling factor; tight and slow");
    aux_add_min_sub(table, "TSF", "as minVolume, by the total scaling factor; tight and slow");
    aux_add_min_sub(table, "shortestGenVol", "the shortest generator goes, for the least volume");
    aux_add_min_sub(table, "shortestGenTSF",
                    "the shortest generator goes, for the least total scaling; the fastest of "
                    "these six");
    aux_add_min_sub(table, "scalingDet",
                    "as minVolume, by the determinants; not recommended, the result can be "
                    "arbitrarily large");
    return table;
}


// Own methods ------------------------------------------------------------------------------------

/// Raises if the result of the own method `name` is no reduction of Z to the order.
void aux_check_result(const std::string &name, const Zonotope &Z, const Zonotope &reduced,
                      int order) {
    const std::string returned = "the reduction '" + name + "' returned a zonotope with ";
    if (reduced.dim() != Z.dim()) {
        CORA_FAIL(Error::wrong_value, returned + "dimension " + std::to_string(reduced.dim()) +
                                          " for one of dimension " + std::to_string(Z.dim()));
    }
    if (reduced.nr_generators() > order * Z.dim()) {
        CORA_FAIL(Error::wrong_value,
                  returned + std::to_string(reduced.nr_generators()) +
                      " generators, more than order * n = " + std::to_string(order * Z.dim()));
    }
}

/// An own reduction with the check of its result.
Run aux_checked(const std::string &name, const Reduction &f) {
    return [name, f](const Zonotope &Z, const ReductionArguments &a) {
        Zonotope reduced = f(Z, int(a.order));
        aux_check_result(name, Z, reduced, int(a.order));
        return reduced;
    };
}

} // namespace


// ===========================================  MAIN  =========================================== //

void register_reduction(const std::string &name, const Reduction &f, const MethodDoc &doc,
                        bool replace) {
    // 1. refused: an empty function
    if (!f) {
        CORA_FAIL(Error::wrong_value, "the reduction '" + name + "' is an empty function");
    }
    // 2. the function with the check of its result, under its name
    detail::reduction_registry().add(detail::reduction_owner(), name, {aux_checked(name, f)}, doc,
                                     replace);
}

namespace detail {

Registry<ReductionEntry> &reduction_registry() {
    // 1. made with the methods of the library on the first call
    static Registry<ReductionEntry> &table = aux_filled();
    return table;
}

Owner reduction_owner() {
    // 1. the operation of the class
    return {typeid(Zonotope), "Zonotope", "reduce"};
}

} // namespace detail
} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
