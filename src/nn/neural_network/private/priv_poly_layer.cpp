// priv_poly_layer - the layer of order k on a polynomial zonotope, neuron by neuron
//
// See also: priv_layers.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       13-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nonlinear/@nnActivationLayer/evaluatePolyZonotope.m
// CORA.cpp: coracpp/neuralNetwork/evaluate_factors

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "nn/neural_network/private/priv_activation_poly.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_poly_power.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numeric>
#include <ranges>
#include <vector>

using namespace cora::sets;

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Column = std::vector<double>;

/// The rows on the host: the generators as columns of n entries.
struct Host {
    int64_t n = 0;
    Column c;
    std::vector<Column> G, GI;
    Exponents E;
    std::vector<int64_t> ids, gi_src;
    int64_t last_id = 0;
};


// The host rows -----------------------------------------------------------------------------------

/// The columns of an (n, k) tensor.
std::vector<Column> aux_columns(const Tensor &T) {
    const int64_t n = T.shape()[0], k = T.shape()[1];
    const std::vector<double> data = T.data();
    const Column zero(std::size_t(n), 0.0);
    std::vector<Column> out(std::size_t(k), zero);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < k; ++j) {
            out[std::size_t(j)][std::size_t(i)] = data[std::size_t(i * k + j)];
        }
    }
    return out;
}

/// The tensor (n, k) of columns, made like `like`.
Tensor aux_tensor(const Tensor &like, const std::vector<Column> &columns, int64_t n) {
    // row-major, as the tensor
    const int64_t k = int64_t(columns.size());
    std::vector<double> data(std::size_t(n * k));
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < k; ++j) {
            data[std::size_t(i * k + j)] = columns[std::size_t(j)][std::size_t(i)];
        }
    }
    return Tensor::like(like, data, {n, k});
}

Host aux_load(const PrivRows &r) {
    // the tensors to the host, the exponents and identifiers as they are
    Host h;
    h.n = r.c.shape()[0];
    h.c = r.c.data();
    h.G = aux_columns(r.G);
    h.GI = aux_columns(r.GI);
    h.E = r.E;
    h.ids = r.ids;
    h.gi_src = r.gi_src;
    h.last_id = r.last_id;
    return h;
}

void aux_store(PrivRows &r, const Host &h) {
    // the host rows back into tensors made like the centre
    r.c = Tensor::like(r.c, h.c, {h.n, 1});
    r.G = aux_tensor(r.c, h.G, h.n);
    r.GI = aux_tensor(r.c, h.GI, h.n);
    r.E = h.E;
    r.ids = h.ids;
    r.gi_src = h.gi_src;
    r.last_id = h.last_id;
    r.even = priv_even_mask(r.c, r.E);
}


// The factors -------------------------------------------------------------------------------------

/// n new factors: a row of every exponent, and n columns with a one in the new rows' place.
void aux_new_factors(Host &h, std::size_t count) {
    const std::size_t p = h.ids.size();
    for (std::vector<int> &column : h.E) {
        column.resize(p + count, 0);
    }
    h.last_id = std::max(h.last_id, h.ids.empty() ? int64_t{0}
                                                  : *std::max_element(h.ids.begin(), h.ids.end()));
    for (std::size_t j = 0; j < count; ++j) {
        std::vector<int> column(p + count, 0);
        column[p + j] = 1;
        h.E.push_back(column);
        h.ids.push_back(++h.last_id);
    }
}

/// The independent generators as dependent ones with factors of their own.
void aux_restructure(Host &h) {
    const std::size_t q = h.GI.size();
    aux_new_factors(h, q);
    h.G.insert(h.G.end(), h.GI.begin(), h.GI.end());
    h.GI.clear();
    h.gi_src.clear();
}

/// The columns of diag(d) as independent generators, without keep_zero only those whose entry is
/// not known to be zero (NaN stays: it is no error of zero).
void aux_add_diagonal(Host &h, const Column &d, bool keep_zero) {
    for (std::size_t i = 0; i < d.size(); ++i) {
        if (!keep_zero && d[i] <= 0) {
            continue;
        }
        Column column(std::size_t(h.n), 0.0);
        column[i] = d[i];
        h.GI.push_back(column);
        h.gi_src.push_back(-1);
    }
}


// The reduction -----------------------------------------------------------------------------------

/// The reduction: the longest generators (an all-even one counts half) stay, the others
/// become the box d. The shift of an all-even generator g a^e in [0, g] is g / 2 with the
/// radius g / 2 (a shift by g / 4 would miss the top of the generator).
Column aux_reduce(Host &h, double nr_gen) {
    Column d(std::size_t(h.n), 0.0);
    const double N = double(h.n);
    const std::size_t P = h.G.size(), Q = h.GI.size();
    if (!(nr_gen < double(P + Q))) {
        return d;
    }
    const double order = nr_gen / N;
    const std::size_t keep = std::size_t(std::max(0.0, std::floor(N * order - N)));
    if (double(P + Q) > N * order) {
        // the squared length of every generator, an all-even one halved
        const auto even = [&](std::size_t j) {
            return j < P &&
                   std::all_of(h.E[j].begin(), h.E[j].end(), [](int e) { return e % 2 == 0; });
        };
        Column len(P + Q, 0.0);
        for (std::size_t j = 0; j < P + Q; ++j) {
            for (const double g : (j < P ? h.G[j] : h.GI[j - P])) {
                len[j] += (even(j) ? 0.25 : 1.0) * g * g;
            }
        }
        std::vector<std::size_t> order_of(P + Q);
        std::iota(order_of.begin(), order_of.end(), std::size_t{0});
        std::sort(order_of.begin(), order_of.end(), [&](std::size_t a, std::size_t b) {
            return len[a] != len[b] ? len[a] > len[b] : a < b;
        });
        // the removed ones into the shift and the box
        std::vector<bool> removed(P + Q, false);
        for (std::size_t k = std::min(keep, P + Q); k < P + Q; ++k) {
            removed[order_of[k]] = true;
        }
        for (std::size_t j = 0; j < P + Q; ++j) {
            if (!removed[j]) {
                continue;
            }
            const Column &g = j < P ? h.G[j] : h.GI[j - P];
            for (std::size_t i = 0; i < g.size(); ++i) {
                d[i] += even(j) ? 0.5 * std::abs(g[i]) : std::abs(g[i]);
                if (even(j)) {
                    h.c[i] += 0.5 * g[i];
                }
            }
        }
        // the kept columns, and the exponents they keep
        std::vector<Column> G, GI;
        Exponents E;
        std::vector<int64_t> src;
        for (std::size_t j = 0; j < P; ++j) {
            if (!removed[j]) {
                G.push_back(h.G[j]);
                E.push_back(h.E[j]);
            }
        }
        for (std::size_t j = 0; j < Q; ++j) {
            if (!removed[P + j]) {
                GI.push_back(h.GI[j]);
                src.push_back(h.gi_src[j]);
            }
        }
        h.G = G;
        h.GI = GI;
        h.E = E;
        h.gi_src = src;
    }
    // the factors that no generator uses leave
    std::vector<std::size_t> used;
    for (std::size_t r = 0; r < h.ids.size(); ++r) {
        if (std::any_of(h.E.begin(), h.E.end(),
                        [&](const std::vector<int> &col) { return col[r] > 0; })) {
            used.push_back(r);
        }
    }
    // the exponents of the used factors only
    Exponents E;
    E.reserve(h.E.size());
    for (const std::vector<int> &col : h.E) {
        std::vector<int> kept;
        kept.reserve(used.size());
        for (const std::size_t r : used) {
            kept.push_back(col[r]);
        }
        E.push_back(kept);
    }
    std::vector<int64_t> ids;
    ids.reserve(used.size());
    for (const std::size_t r : used) {
        ids.push_back(h.ids[r]);
    }
    h.last_id = std::max(h.last_id, h.ids.empty() ? int64_t{0}
                                                  : *std::max_element(h.ids.begin(), h.ids.end()));
    h.E = E;
    h.ids = ids;
    return d;
}

/// The generators of equal exponents added in the first one's place, nested to the right from
/// zero (g1 + (g2 + (... + 0)), the order of the proved compactGens), and those that are zero
/// dropped.
void aux_merge(Host &h) {
    // the columns of each exponent, in the order of their first occurrence
    std::map<std::vector<int>, std::size_t> place;
    std::vector<std::vector<std::size_t>> members;
    for (std::size_t j = 0; j < h.G.size(); ++j) {
        const auto [it, fresh] = place.emplace(h.E[j], members.size());
        if (fresh) {
            members.emplace_back();
        }
        members[it->second].push_back(j);
    }
    // each sum from the last member to the first, the nonzero ones kept
    std::vector<Column> G;
    Exponents E;
    for (const std::vector<std::size_t> &cols : members) {
        Column sum(std::size_t(h.n), 0.0);
        for (const std::size_t j : std::ranges::reverse_view(cols)) {
            for (std::size_t i = 0; i < sum.size(); ++i) {
                sum[i] = h.G[j][i] + sum[i];
            }
        }
        if (std::all_of(sum.begin(), sum.end(), [](double v) { return v == 0.0; })) {
            continue;
        }
        G.push_back(sum);
        E.push_back(h.E[cols.front()]);
    }
    h.G = G;
    h.E = E;
}

/// The independent generators that are zero dropped.
void aux_drop_zero_gi(Host &h) {
    std::vector<Column> GI;
    std::vector<int64_t> src;
    for (std::size_t j = 0; j < h.GI.size(); ++j) {
        if (std::all_of(h.GI[j].begin(), h.GI[j].end(), [](double v) { return v == 0.0; })) {
            continue;
        }
        GI.push_back(h.GI[j]);
        src.push_back(h.gi_src[j]);
    }
    h.GI = GI;
    h.gi_src = src;
}

/// The pre-evaluation reduction: down to the number of generators that keeps the powers within
/// max_gens_post, then the independent generators as dependent ones if remove_gi.
void aux_pre_reduce(Host &h, int max_order, bool remove_gi, const NnOptions &options) {
    double limit = double(h.G.size() + h.GI.size());
    if (options.num_generators > 0) {
        limit = std::min(limit, double(options.num_generators));
    }
    const int64_t post =
        options.max_gens_post >= 0 ? options.max_gens_post : 100 * options.num_generators;
    if (options.do_pre_order_reduction && post > 0) {
        limit = std::min(limit, std::pow(double(post), 1.0 / double(max_order)));
    }
    if (double(h.G.size() + h.GI.size()) > limit) {
        const Column d = aux_reduce(h, limit);
        aux_add_diagonal(h, d, false);
    }
    if (!h.GI.empty() && remove_gi) {
        aux_restructure(h);
    }
}

/// Whether the independent generators become dependent ones: asked for, or the default of the
/// options.
bool aux_remove_gi(const NnOptions &options) {
    return options.remove_gi.value_or(!options.add_approx_error_to_gi);
}

/// The reduction before the powers: the rows reduced as far as the largest order allows.
void aux_reduce_before(PrivRows &r, const std::vector<int> &orders, const NnOptions &options) {
    const int max_order = *std::max_element(orders.begin(), orders.end());
    Host h = aux_load(r);
    aux_pre_reduce(h, max_order, aux_remove_gi(options), options);
    aux_store(r, h);
}

/// The polynomial of every neuron and the largest degree among them.
struct Polys {
    std::vector<PrivApprox> approx;
    int degree = 1;
};

/// The polynomial of every neuron over its range: the line of the neurons of order 1, the
/// polynomial of the method for the others.
Polys aux_polys(Activation activation, const std::vector<int> &orders, const Tensor &lower,
                const Tensor &upper, const NnOptions &options) {
    const std::vector<double> lo = lower.data(), hi = upper.data();
    // the lines of all neurons at once, where the method has them
    const bool lines =
        options.poly_method == PolyMethod::singh || options.poly_method == PolyMethod::regression;
    std::vector<double> slope, middle, reach;
    if (lines) {
        const PrivLine line = priv_line(activation, lower, upper, options);
        const Tensor lo_t = line.offset - line.radius, hi_t = line.offset + line.radius;
        const Tensor mid_t = (lo_t + hi_t) * 0.5;
        slope = line.slope.data();
        middle = mid_t.data();
        reach = (hi_t - mid_t).maximum(mid_t - lo_t).data();
    }
    // the polynomial of every neuron
    Polys out;
    out.approx.resize(orders.size());
    for (std::size_t i = 0; i < orders.size(); ++i) {
        if (lines && orders[i] <= 1) {
            out.approx[i] = {{slope[i], middle[i]}, reach[i]};
        } else {
            out.approx[i] =
                priv_approx_poly(activation, std::min(lo[i], hi[i]), std::max(lo[i], hi[i]),
                                 std::max(orders[i], 1), options.poly_method);
        }
        out.degree = std::max(out.degree, int(out.approx[i].coeffs.size()) - 1);
    }
    return out;
}

/// The polynomial of every neuron on its row: the exponents of the powers and the generators in
/// the layout of the largest degree (a lower one's are zero); returns the neurons' errors.
Column aux_evaluate(Host &h, const Polys &polys) {
    const int64_t n = h.n, hd = int64_t(h.G.size()), q = int64_t(h.GI.size());
    std::vector<Column> G(std::size_t(priv_power_dep_size(hd, polys.degree)),
                          Column(std::size_t(n), 0.0));
    std::vector<Column> GI(std::size_t(priv_power_ind_size(hd, q, polys.degree)),
                           Column(std::size_t(n), 0.0));
    Column d(std::size_t(n), 0.0);
    // the rows of the neuron i, and its polynomial
    for (int64_t i = 0; i < n; ++i) {
        Column gi_row, g_row;
        for (const Column &col : h.G) {
            g_row.push_back(col[std::size_t(i)]);
        }
        for (const Column &col : h.GI) {
            gi_row.push_back(col[std::size_t(i)]);
        }
        const PrivNeuron y =
            priv_eval_poly(h.c[std::size_t(i)], g_row, gi_row, polys.approx[std::size_t(i)].coeffs);
        // + 0.0: a zero coefficient times a negative generator is -0, the oracle's zero is +0
        h.c[std::size_t(i)] = y.c + 0.0;
        for (std::size_t k = 0; k < y.G.size(); ++k) {
            G[k][std::size_t(i)] = y.G[k] + 0.0;
        }
        for (std::size_t k = 0; k < y.GI.size(); ++k) {
            GI[k][std::size_t(i)] = y.GI[k] + 0.0;
        }
        d[std::size_t(i)] = polys.approx[std::size_t(i)].d;
    }
    // the exponents of the powers, the generators in their layout
    h.E = priv_power_exponents(h.E, polys.degree);
    h.G = G;
    h.GI = GI;
    h.gi_src.resize(GI.size(), -1);
    return d;
}

/// The reduction after the powers where the generators are too many (the errors d become the
/// reduction's box), else the exponents merged.
void aux_reduce_after(Host &h, Column &d, const NnOptions &options) {
    const double nnz = double(std::count_if(d.begin(), d.end(), [](double v) { return v != 0.0; }));
    const double total = double(h.G.size() + h.GI.size()) + nnz;
    if (options.num_generators > 0 && double(options.num_generators) < total) {
        aux_add_diagonal(h, d, true);
        d = aux_reduce(h, double(options.num_generators));
        aux_drop_zero_gi(h);
        if (!h.GI.empty() && aux_remove_gi(options)) {
            aux_restructure(h);
        }
    } else {
        aux_merge(h);
        aux_drop_zero_gi(h);
    }
}

/// The approximation errors d as independent generators or as new factors, if they are used.
void aux_add_errors(Host &h, const Column &d, bool errors_in_gi, const NnOptions &options) {
    if (!options.use_approx_error) {
        return;
    }
    if (errors_in_gi) {
        aux_add_diagonal(h, d, false);
        return;
    }
    std::size_t count = 0;
    for (const double v : d) {
        count += v <= 0 ? 0 : 1; // NaN stays
    }
    aux_new_factors(h, count);
    for (std::size_t i = 0; i < d.size(); ++i) {
        if (d[i] <= 0) {
            continue;
        }
        Column column(std::size_t(h.n), 0.0);
        column[i] = d[i];
        h.G.push_back(column);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The layer ---------------------------------------------------------------------------------------

void priv_layer_poly(PrivRows &r, Activation activation, const std::vector<int> &orders,
                     bool errors_in_gi, const NnOptions &options, std::vector<double> *errors) {
    // 1. the reduction before the powers
    aux_reduce_before(r, orders, options);
    // 2. the range of every neuron
    const auto [lower, upper] = priv_bounds(r);
    // 3. the polynomial of every neuron, and the largest degree
    const Polys polys = aux_polys(activation, orders, lower, upper, options);
    // 4. the rows reloaded
    Host h = aux_load(r);
    // 5. the polynomial of every neuron on its row, and the errors it leaves
    Column d = aux_evaluate(h, polys);
    // 6. the reduction after the powers, or the exponents merged
    aux_reduce_after(h, d, options);
    // 7. the errors, as independent generators or as new factors
    aux_add_errors(h, d, errors_in_gi, options);
    // 8. the errors, if asked for
    if (errors) {
        *errors = d;
    }
    // 9. the rows stored
    aux_store(r, h);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
