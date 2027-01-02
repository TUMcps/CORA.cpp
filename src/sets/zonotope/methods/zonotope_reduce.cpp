// zonotope_reduce - the methods of Zonotope::reduce by name
//
// The methods of the library with what each is good for, and the ones a program adds. The words
// tight, loose, fast and slow of the reductions come from random reachable sets in 2, 4 and 10
// dimensions reduced to order 2: the mean width over the exact one, and the time.
//
// Syntax:
//           table = methods::zonotope_reduce();
//           fraction = methods::reduce_takes_fraction(name);
//
// Inputs:
//           name - the name of a reduction
//
// Outputs:
//           table - the methods of the operation, the ones of the library first
//           fraction - whether the order of the reduction may be a fraction
//
// See also: Zonotope::reduce, cora/global/methods.h
//
// References: none (a table of names; the papers are with the methods it calls)

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/methods.h"
#include "cora/global/registry.h"
#include "cora/sets/zonotope/methods.h"

#include "cora/global/error.h"
#include "cora/sets/zonotope/zonotope.h"

#include <set>
#include <string>
#include <vector>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The reductions ----------------------------------------------------------------------------------

using Reduce = Methods<Zonotope(const Zonotope &, int, const ReductionArguments &)>;

/// The method that removes generators one by one by the criterion `name`; its order may be a
/// fraction.
Reduce::Function aux_min_sub(const std::string &name) {
    return [name](const Zonotope &Z, int /*order*/, const ReductionArguments &o) {
        return Z.reduce_min_sub(name, o.order).first;
    };
}

/// Raises if the result of the own method `name` is no reduction of Z to the order.
void aux_check_reduced(const std::string &name, const Zonotope &reduced, const Zonotope &Z,
                       const int &order, const ReductionArguments & /*options*/) {
    const std::string returned = "the method '" + name + "' returned a zonotope with ";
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

/// What help("register") says of the reductions.
RegistryDoc aux_reduce_doc() {
    return {"an order reduction of a zonotope",
            "  @cora.register(Zonotope.reduce, \"my_box\", guarantee=\"outer\")\n"
            "  def my_box(Z, order): return Z.interval().zonotope()\n"
            "  Zred = Z.reduce(\"my_box\", 1)",
            "  cora::sets::methods::zonotope_reduce().add(\"my_box\", [](const Zonotope &Z) {\n"
            "      return Z.interval().zonotope(); });\n"
            "  Zred = Z.reduce(\"my_box\", 1);"};
}

/// The reductions of the library, the default first.
std::vector<Reduce::BuiltIn> aux_reductions() {
    return {
        {"girard", "the fastest; boxes the generators closest to an axis",
         [](const Zonotope &Z, int order) { return Z.reduce(order); }},
        {"pca", "fast and tighter than girard; the box lies in principal axes",
         [](const Zonotope &Z, int order) { return Z.reduce_pca(order); }},
        {"scott", "fast and tighter than girard; merges the cheapest generators",
         [](const Zonotope &Z, int order) { return Z.reduce_scott(order); }},
        {"combastel", "as fast as girard; boxes the shortest generators",
         [](const Zonotope &Z, int order) { return Z.reduce_combastel(order); }},
        {"valero", "fast; absorbs the shortest generators in independent ones",
         [](const Zonotope &Z, int order) { return Z.reduce_valero(order); }},
        // the ones that search or solve linear programs
        {"constOpt",
         "a parallelotope of small volume around the reduced generators; linear programs",
         [](const Zonotope &Z, int order) { return Z.reduce_const_opt(order); }},
        {"sadraddini", "linear programs that move the template of pca; slow",
         [](const Zonotope &Z, int order) { return Z.reduce_sadraddini(order); }},
        {"scale", "tight; Girard's template scaled by a linear program",
         [](const Zonotope &Z, int order) { return Z.reduce_scale(order); }},
        // the template for another objective, and the ones of least volume
        {"scaleHausdorff", "tight and slow; as scale, for the least Hausdorff distance",
         [](const Zonotope &Z, int order) { return Z.reduce_scale_hausdorff(order).first; }},
        {"methA", "tight; searches the parallelotope of least volume, up to 4 dimensions",
         [](const Zonotope &Z, int order) { return Z.reduce_meth_a(order); }},
        {"methB", "methA among the filter_length1 longest generators; slow from 10 dimensions",
         [](const Zonotope &Z, int order, const ReductionArguments &o) {
             return Z.reduce_meth_b(order, o.filter_length1);
         }},
        {"methC", "methA on normalized generators, with two filters; slow from 10 dimensions",
         [](const Zonotope &Z, int order, const ReductionArguments &o) {
             return Z.reduce_meth_c(order, o.filter_length1, o.filter_length2);
         }},
        {"cluster", "the generators clustered by direction; tight in 2 dimensions, loose above",
         [](const Zonotope &Z, int order, const ReductionArguments &o) {
             return Z.reduce_cluster(order, o.option);
         }},
        {"adaptive",
         "fast; boxes as many generators as the share `order` of the box allows, so the number of "
         "generators is not fixed",
         [](const Zonotope &Z, int /*order*/, const ReductionArguments &o) {
             return Z.reduce_adaptive(o.order);
         }},
        {"redistribute", "fast and loose; adds the removed generators to the kept ones",
         [](const Zonotope &Z, int order) { return Z.reduce_redistribute(order); }},
        {"methF",
         "a parallelotope from merging correlated generators, whatever the order; loose from 4 "
         "dimensions",
         [](const Zonotope &Z, int /*order*/) { return Z.reduce_meth_f(); }},
        // the ones that remove generators one by one
        {"minVolume",
         "the tightest; generators removed one by one for the least volume, very slow "
         "from 4 dimensions",
         aux_min_sub("minVolume")},
        {"VSF", "as minVolume, by the volume scaling factor; tight and slow", aux_min_sub("VSF")},
        {"TSF", "as minVolume, by the total scaling factor; tight and slow", aux_min_sub("TSF")},
        {"shortestGenVol", "the shortest generator goes, for the least volume",
         aux_min_sub("shortestGenVol")},
        {"shortestGenTSF",
         "the shortest generator goes, for the least total scaling; the fastest of "
         "these six",
         aux_min_sub("shortestGenTSF")},
        {"scalingDet",
         "as minVolume, by the determinants; not recommended, the result can be "
         "arbitrarily large",
         aux_min_sub("scalingDet")}};
}

/// The table with the methods of the library.
Reduce &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Reduce({typeid(Zonotope), "Zonotope", "reduce"}, aux_reduce_doc(), aux_reductions(),
                       aux_check_reduced);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The tables --------------------------------------------------------------------------------------

Reduce &zonotope_reduce() {
    // 1. made with the methods of the library on the first call
    static Reduce &table = aux_table();
    // 2. result
    return table;
}

bool reduce_takes_fraction(const std::string &name) {
    // 1. a share of the box, and the ones that remove generators one by one
    static const std::set<std::string> names{"adaptive",       "minVolume",      "VSF",       "TSF",
                                             "shortestGenVol", "shortestGenTSF", "scalingDet"};
    // 2. result
    return names.contains(name);
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
