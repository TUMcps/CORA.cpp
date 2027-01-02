// priv_restructure - the restructurings of a polynomial zonotope by a reduction method
//
// What is chosen and removed is decided on the host from the generators: the length of a
// dependent generator (an even one counts at half) and the volume of the box that a factor or an
// independent generator adds to a hundredth of the box of the set.
//
// Syntax:
//           T = priv_restructure_reduce(S, name, order, gen_order);
//
// See also: restructure, priv_restructure.h

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/private/priv_restructureZono.m
// CORA: contSet/@polyZonotope/private/priv_restructureReduce.m
// CORA: contSet/@polyZonotope/private/priv_restructureReduceFull.m
// CORA: contSet/@polyZonotope/private/priv_restructureReducePart.m
// CORA: contSet/@polyZonotope/private/priv_restructureReduceDI.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/poly_zonotope/private/priv_restructure.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/methods.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Selections --------------------------------------------------------------------------------------

using Index = std::vector<int64_t>;

/// 0, ..., count - 1.
Index aux_range(int64_t count) {
    Index out(static_cast<std::size_t>(count));
    std::iota(out.begin(), out.end(), 0);
    return out;
}

/// The positions of 0, ..., count - 1 that are not in `gone`.
Index aux_others(int64_t count, const Index &gone) {
    std::vector<char> drop(static_cast<std::size_t>(count), 0);
    for (const int64_t j : gone) {
        drop[std::size_t(j)] = 1;
    }
    Index out;
    for (int64_t j = 0; j < count; ++j) {
        if (!drop[std::size_t(j)]) {
            out.push_back(j);
        }
    }
    return out;
}

/// The positions sorted by the values, equal ones in their order.
Index aux_sorted(const std::vector<double> &value, bool descending) {
    Index out = aux_range(int64_t(value.size()));
    std::stable_sort(out.begin(), out.end(), [&](int64_t a, int64_t b) {
        const double x = value[std::size_t(a)], y = value[std::size_t(b)];
        return descending ? x > y : x < y;
    });
    return out;
}

/// The whole number of `x` generators or factors that have to go, 0 for a negative one.
int64_t aux_whole(double x, int64_t most) {
    return x > 0 ? std::min<int64_t>(most, int64_t(std::min(x, 1e18))) : 0;
}

/// The exponents of the columns `cols`, over the factors `rows`.
Exponents aux_exponents(const Exponents &E, const Index &cols, const Index &rows) {
    Exponents out;
    for (const int64_t j : cols) {
        std::vector<int> e;
        for (const int64_t i : rows) {
            e.push_back(E[std::size_t(j)][std::size_t(i)]);
        }
        out.push_back(std::move(e));
    }
    return out;
}

/// The columns that depend on one of the factors.
Index aux_depending(const Exponents &E, const Index &factors) {
    Index out;
    for (std::size_t j = 0; j < E.size(); ++j) {
        if (std::any_of(factors.begin(), factors.end(),
                        [&](int64_t i) { return E[j][std::size_t(i)] > 0; })) {
            out.push_back(int64_t(j));
        }
    }
    return out;
}

/// The squared lengths of the generator rows, an even dependent one at half its length (E empty:
/// no row is even).
std::vector<double> aux_lengths(const Tensor &G, const Exponents &E) {
    const int64_t m = G.shape()[0], n = G.shape()[1];
    const std::vector<double> g = G.data();
    std::vector<double> len(static_cast<std::size_t>(m), 0.0);
    for (int64_t j = 0; j < m; ++j) {
        const double w = !E.empty() && priv_is_even(E[std::size_t(j)]) ? 0.25 : 1.0;
        for (int64_t i = 0; i < n; ++i) {
            len[std::size_t(j)] += w * g[std::size_t(j * n + i)] * g[std::size_t(j * n + i)];
        }
    }
    return len;
}


// Zonotopes ---------------------------------------------------------------------------------------

/// The zonotope reduced by the method.
Zonotope aux_reduced(const Zonotope &Z, const std::string &name, double order) {
    return Z.reduce(name, order);
}

/// The zonotope of the dependent generators `cols` and the independent ones GI around 0.
Zonotope aux_zonotope_of(const PolyZonotope &S, const Index &cols, const Tensor &GI) {
    const PolyZonotope part(S.center().zeros_like(), priv_rows(S.generators(), cols), GI,
                            aux_exponents(S.exponents(), cols, aux_range(int64_t(S.ids().size()))),
                            S.ids(), detail::Verbatim{});
    return priv_zonotope(part);
}

/// The radius per coordinate of the box of Z.
std::vector<double> aux_radius(const Zonotope &Z) {
    const Interval box = Z.interval();
    return ((box.sup() - box.inf()) * 0.5).data();
}

/// A hundredth of the radius of the box of the set, what the volumes are compared with.
std::vector<double> aux_reference(const PolyZonotope &S) {
    std::vector<double> r = aux_radius(priv_zonotope(S));
    for (double &x : r) {
        x /= 100;
    }
    return r;
}

/// Per factor the product (or the sum) of the radii of the box of its generators, each radius
/// enlarged by `ref` for the product.
std::vector<double> aux_factor_volumes(const PolyZonotope &S, const std::vector<double> &ref,
                                       bool product) {
    std::vector<double> out;
    const Tensor none = S.center().zeros_like({0, S.dim()});
    for (int64_t i = 0; i < int64_t(S.ids().size()); ++i) {
        const std::vector<double> r =
            aux_radius(aux_zonotope_of(S, aux_depending(S.exponents(), {i}), none));
        double v = product ? 1.0 : 0.0;
        for (std::size_t k = 0; k < r.size(); ++k) {
            v = product ? v * (r[k] + ref[k]) : v + r[k];
        }
        out.push_back(v);
    }
    return out;
}


// The result --------------------------------------------------------------------------------------

/// The set c + kept dependent generators (G, E over the factors id) + one new factor per row of
/// `add` + the independent generators GI; factors that no generator uses go.
PolyZonotope aux_joined(const PolyZonotope &from, const Tensor &c, const Tensor &G,
                        const Exponents &E, const std::vector<int64_t> &id, const Tensor &add,
                        const Tensor &GI) {
    const int64_t k = add.shape()[0];
    // identifiers above those of the set, so that a new factor is none of the removed ones
    const std::vector<int64_t> all = priv_append_fresh_ids(from.ids(), k);
    std::vector<int64_t> ids = id;
    ids.insert(ids.end(), all.end() - k, all.end());
    Exponents out = priv_padded_exponents(E, id.size(), k);
    priv_drop_unused_ids(out, ids);
    return {c, Tensor::concat({G, add}, -2), GI, std::move(out), std::move(ids)};
}

/// The identifiers of the factors `rows`.
std::vector<int64_t> aux_ids(const PolyZonotope &S, const Index &rows) {
    std::vector<int64_t> out;
    for (const int64_t i : rows) {
        out.push_back(S.ids()[std::size_t(i)]);
    }
    return out;
}

/// The independent generators of the result: none.
Tensor aux_none(const PolyZonotope &S) { return S.center().zeros_like({0, S.dim()}); }


// Reduce ------------------------------------------------------------------------------------------

/// The factors of the smallest volume that have to go so that at most order * n factors are left.
Index aux_smallest_factors(const PolyZonotope &S, double order) {
    const auto n = double(S.dim());
    const auto p = int64_t(S.ids().size());
    if (!((double(p) + n) / n > order)) {
        return {};
    }
    const Index by_volume = aux_sorted(aux_factor_volumes(S, aux_reference(S), true), false);
    const int64_t count = aux_whole(std::ceil(double(p) + n - n * order), p);
    return {by_volume.begin(), by_volume.begin() + count};
}

/// The generators `columns` and, if more than gen_order * n would be left, the shortest others; the
/// number of those is rounded up or down.
Index aux_with_shortest(const PolyZonotope &S, Index columns, double gen_order, bool up) {
    const Index kept = aux_others(S.num_dependent(), columns);
    const double n = double(S.dim());
    const double over = double(kept.size()) + n - gen_order * n;
    const int64_t excess = aux_whole(up ? std::ceil(over) : over, int64_t(kept.size()));
    if (excess > 0) {
        const Exponents E = aux_exponents(S.exponents(), kept, aux_range(int64_t(S.ids().size())));
        const Index by_length = aux_sorted(aux_lengths(priv_rows(S.generators(), kept), E), false);
        for (int64_t k = 0; k < excess; ++k) {
            columns.push_back(kept[std::size_t(by_length[std::size_t(k)])]);
        }
    }
    return columns;
}

/// The set without the generators `columns` and the factors `gone`, with the generators of `add` on
/// new factors, the center moved by that of `add` and the independent generators GI.
PolyZonotope aux_replaced(const PolyZonotope &S, const Index &columns, const Index &gone,
                          const Zonotope &add, const Tensor &GI) {
    const Index kept = aux_others(S.num_dependent(), columns);
    const Index rows = aux_others(int64_t(S.ids().size()), gone);
    return aux_joined(S, S.center() + add.center(), priv_rows(S.generators(), kept),
                      aux_exponents(S.exponents(), kept, rows), aux_ids(S, rows), add.generators(),
                      GI);
}


// Reduce, the full family -------------------------------------------------------------------------

/// The volume that each factor and then each independent generator (a row of GI) adds.
std::vector<double> aux_volumes(const PolyZonotope &S, const Tensor &GI) {
    const int64_t n = S.dim();
    const std::vector<double> ref = aux_reference(S), g = GI.data();
    std::vector<double> volume = aux_factor_volumes(S, ref, true);
    for (int64_t j = 0; j < GI.shape()[0]; ++j) {
        double v = 1;
        for (int64_t i = 0; i < n; ++i) {
            v *= std::abs(g[std::size_t(j * n + i)]) + ref[std::size_t(i)];
        }
        volume.push_back(v);
    }
    return volume;
}

/// Which of the p factors go, and which independent generators stay as factors or stay as they are.
struct Split {
    Index gone_factors, kept_ind, gone_ind;
};

/// The split in which the `keep` largest values (the p factors first) stay.
Split aux_split(const std::vector<double> &value, int64_t p, int64_t keep) {
    const Index order = aux_sorted(value, true);
    Split out;
    for (std::size_t k = 0; k < order.size(); ++k) {
        const int64_t j = order[k];
        if (j >= p) {
            (int64_t(k) < keep ? out.kept_ind : out.gone_ind).push_back(j - p);
        } else if (int64_t(k) >= keep) {
            out.gone_factors.push_back(j);
        }
    }
    return out;
}

/// The full family: the removed factors and the independent generators of Z that do not stay become
/// independent generators.
PolyZonotope aux_full(const PolyZonotope &S, const Zonotope &Z, const Split &split) {
    const Index columns = aux_depending(S.exponents(), split.gone_factors);
    const Zonotope box = aux_zonotope_of(S, columns, aux_none(S));
    const Index kept = aux_others(S.num_dependent(), columns);
    const Index rows = aux_range(int64_t(S.ids().size()));
    const Tensor &G = Z.generators();
    return aux_joined(S, S.center() + Z.center() + box.center(), priv_rows(S.generators(), kept),
                      aux_exponents(S.exponents(), kept, rows), S.ids(),
                      priv_rows(G, split.kept_ind),
                      Tensor::concat({box.generators(), priv_rows(G, split.gone_ind)}, -2));
}


// Reduce, the part family -------------------------------------------------------------------------

/// The cost of each factor (the lengths of its generators) and then of each row of GI.
std::vector<double> aux_costs(const PolyZonotope &S, const Tensor &GI) {
    const std::vector<double> len = aux_lengths(S.generators(), S.exponents());
    std::vector<double> cost;
    for (int64_t i = 0; i < int64_t(S.ids().size()); ++i) {
        double v = 0;
        for (const int64_t j : aux_depending(S.exponents(), {i})) {
            v += len[std::size_t(j)];
        }
        cost.push_back(v);
    }
    const std::vector<double> len_ind = aux_lengths(GI, {});
    cost.insert(cost.end(), len_ind.begin(), len_ind.end());
    return cost;
}

/// The part family after the split: all factors stay and the kept independent generators of Z
/// become factors, or the removed factors and the independent generators are reduced to order 1.
PolyZonotope aux_part(const PolyZonotope &S, const std::string &name, const Zonotope &Z,
                      const Split &split) {
    if (split.gone_factors.empty()) {
        return split.kept_ind.empty()
                   ? S
                   : aux_joined(S, S.center() + Z.center(), S.generators(), S.exponents(), S.ids(),
                                priv_rows(Z.generators(), split.kept_ind),
                                priv_rows(Z.generators(), split.gone_ind));
    }
    const Index columns = aux_depending(S.exponents(), split.gone_factors);
    const Zonotope box =
        aux_reduced(aux_zonotope_of(S, columns, S.independent_generators()), name, 1);
    return aux_replaced(S, columns, split.gone_factors, Zonotope(box.center(), aux_none(S)),
                        box.generators());
}


// Reduce, the DI family ---------------------------------------------------------------------------

/// The set with constants in the center and the independent generators on factors of their own.
PolyZonotope aux_all_factors(const PolyZonotope &S) {
    const PolyZonotope folded = S.compact();
    return aux_joined(S, folded.center(), folded.generators(), folded.exponents(), folded.ids(),
                      folded.independent_generators(), aux_none(S));
}

/// The shortest generators reduced to order 1 on new factors; all factors stay.
PolyZonotope aux_without_shortest(const PolyZonotope &S, const std::string &name,
                                  double gen_order) {
    const int64_t m = S.num_dependent(), d = int64_t(S.ids().size());
    const Index by_length = aux_sorted(aux_lengths(S.generators(), S.exponents()), false);
    const int64_t count = aux_whole(std::ceil(double(m) - (gen_order - 1) * double(S.dim())), m);
    const Index gone(by_length.begin(), by_length.begin() + count);
    const Zonotope Z =
        aux_reduced(Zonotope(S.center().zeros_like(), priv_rows(S.generators(), gone)), name, 1);
    const Index kept = aux_others(m, gone);
    return aux_joined(S, S.center() + Z.center(), priv_rows(S.generators(), kept),
                      aux_exponents(S.exponents(), kept, aux_range(d)), S.ids(), Z.generators(),
                      aux_none(S));
}

/// The factors whose box has the smallest sum of radii go, and the shortest generators if there
/// are still too many; all of them reduced to order 1 on new factors.
PolyZonotope aux_without_factors(const PolyZonotope &S, const std::string &name, double order,
                                 double gen_order) {
    const auto d = double(S.ids().size());
    const Index by_volume = aux_sorted(aux_factor_volumes(S, {}, false), false);
    const int64_t count = aux_whole(std::ceil(d - (order - 1) * double(S.dim())), int64_t(d));
    const Index gone(by_volume.begin(), by_volume.begin() + count);
    const Index columns = aux_with_shortest(S, aux_depending(S.exponents(), gone), gen_order, true);
    const Zonotope Z = aux_reduced(aux_zonotope_of(S, columns, aux_none(S)), name, 1);
    return aux_replaced(S, columns, gone, Z, aux_none(S));
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope priv_restructure_zono(const PolyZonotope &S, const std::string &name, double order) {
    // 1. the reduced zonotope enclosure
    const Zonotope Z = aux_reduced(priv_zonotope(S), name, order);
    // 2. every generator on a new factor
    return aux_joined(S, Z.center(), aux_none(S), {}, {}, Z.generators(), aux_none(S));
}

PolyZonotope priv_restructure_reduce(const PolyZonotope &S, const std::string &name, double order,
                                     double gen_order) {
    // 1. the factors of the smallest volume go if there are too many
    const Index gone = aux_smallest_factors(S, order);
    // 2. their generators, then the shortest of the others if there are too many
    const Index columns =
        aux_with_shortest(S, aux_depending(S.exponents(), gone), gen_order, false);
    // 3. what goes, and the independent generators, reduced to order 1
    const Zonotope Z =
        aux_reduced(aux_zonotope_of(S, columns, S.independent_generators()), name, 1);
    // 4. its generators on new factors
    return aux_replaced(S, columns, gone, Z, aux_none(S));
}

PolyZonotope priv_restructure_reduce_full(const PolyZonotope &S, const std::string &name,
                                          double order) {
    // 1. the independent part and the order that is left for it
    const Zonotope ind(S.center().zeros_like(), S.independent_generators());
    const auto n = double(S.dim());
    const double room = order - double(S.ids().size()) / n;
    // 2. room for all factors and an order of it: it becomes dependent
    if (room >= 1) {
        const Zonotope Z =
            aux_reduced(ind, name, methods::reduce_takes_fraction(name) ? room : std::floor(room));
        return aux_replaced(S, {}, {}, Z, aux_none(S));
    }
    // 3. of the factors and the independent generators the order * n of largest volume stay
    const Zonotope Z = aux_reduced(ind, name, 1);
    const std::vector<double> volume = aux_volumes(S, Z.generators());
    const Split split =
        aux_split(volume, int64_t(S.ids().size()), aux_whole(order * n, int64_t(volume.size())));
    // 4. the generators of the removed factors and of the others become independent ones
    return aux_full(S, Z, split);
}

PolyZonotope priv_restructure_reduce_part(const PolyZonotope &S, const std::string &name,
                                          double order) {
    // 1. without independent generators nothing changes
    if (S.independent_generators().shape()[0] == 0) {
        return S;
    }
    // 2. the independent part reduced to order 1
    const Zonotope Z =
        aux_reduced(Zonotope(S.center().zeros_like(), S.independent_generators()), name, 1);
    const auto n = double(S.dim());
    const auto p = int64_t(S.ids().size());
    // 3. room for all of it: every independent generator becomes a factor
    if (double(p) / n + 1 < order) {
        return aux_replaced(S, {}, {}, Z, aux_none(S));
    }
    // 4. the order * n most expensive factors and generators stay
    const std::vector<double> cost = aux_costs(S, Z.generators());
    const Split split = aux_split(cost, p, aux_whole(order * n, int64_t(cost.size())));
    // 5. the new factors, and the removed ones as independent generators
    return aux_part(S, name, Z, split);
}

PolyZonotope priv_restructure_reduce_di(const PolyZonotope &S, const std::string &name,
                                        double order, double gen_order) {
    // 1. constants into the center, the independent generators dependent on factors of their own
    const PolyZonotope F = aux_all_factors(S);
    const auto n = double(F.dim()), d = double(F.ids().size()), m = double(F.num_dependent());
    // 2. within both budgets
    if (d <= order * n && m <= gen_order * n) {
        return F;
    }
    // 3. too many generators only, with room for the new factors: the shortest are reduced
    if (m > gen_order * n && d <= (order - 1) * n) {
        return aux_without_shortest(F, name, gen_order);
    }
    // 4. factors go, and more generators if there are still too many
    return aux_without_factors(F, name, order, gen_order);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
