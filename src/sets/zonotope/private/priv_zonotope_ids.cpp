// priv_zonotope_ids - the identifiers of the generators of the result of an operation
//
// An identifier stands for one factor, as in PolyZonotope. A generator keeps it only where the
// result has the same factor: the same generator, its image under a linear map, or a copy while new
// generators enclose the ones that are gone. Where factors are combined, the generator gets a new
// identifier, which ties it to nothing. Without identifiers on the operands nothing is done.
//
// Syntax:
//           Zonotope S = priv_set_ids(R, id);
//           Zonotope S = priv_fresh_ids(R);
//           Zonotope S = priv_untied(R, tied);
//           Zonotope S = priv_keep_ids(R, Z);
//           Zonotope S = priv_lead_ids(R, Z);
//           Zonotope S = priv_joined_ids(R, Z1, Z2);
//           ZonotopeIds::Ptr id = priv_joined_list(Z1, Z2);
//           Zonotope S = priv_source_ids(R, Z, source);
//           Zonotope S = priv_copied_ids(R, Z, q);
//           Zonotope S = priv_copied_ids(R, Z, copied);
//           Zonotope S = priv_paired_ids(R, Z1, Z2, common);
//           Zonotope S = priv_require_ids(R, Z);
//           std::vector<char> same = priv_same_rows(A, B);
//           Zonotope S = priv_kept_and_box(Z, kept, box);
//
// Inputs:
//           R - the result
//           Z - the zonotope it was made of
//           Z1 - the first set of two
//           Z2 - the second set of two
//           id - an identifier or none per generator of R
//           tied - whether a set that R was made of has identifiers
//           source - per generator of R the index of a generator of Z, or -1
//           q - how many leading generators of R are copies; optional, default: all
//           copied - per generator of R whether it is a copy of one of Z
//           common - how many leading generators of R may be tied
//           A - generators (h, n)
//           B - generators (h, n)
//           kept - the generators of Z that stay (k, n), copies in its order
//           box - the generators that enclose the others (q, n)
//
// Outputs:
//           S - R with its identifiers
//           id - the identifiers of the generators of Z1 and Z2
//           same - per row of A whether it equals that of B
//
// See also: priv.h, PolyZonotope::fresh_ids

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA's zonotopes have no identifiers
// CORA.cpp: coracpp/polyZonotope/ids

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/poly_zonotope/private/priv.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Rows --------------------------------------------------------------------------------------------

/// The generators of R and of Z on the host, to compare them bit for bit.
struct Rows {
    std::vector<double> r, z;
    std::size_t batch = 1, h_r = 0, h_z = 0, n = 0;

    Rows(const Zonotope &R, const Zonotope &Z)
        : r(R.generators().detach().data()), z(Z.generators().detach().data()),
          h_r(std::size_t(R.nr_generators())), h_z(std::size_t(Z.nr_generators())),
          n(std::size_t(R.dim())) {
        const Shape shape = Z.batch_shape();
        for (int64_t i = 0; i < shape.size(); ++i) {
            batch *= std::size_t(shape[i]);
        }
    }

    /// Whether generator k of R equals generator s of Z in every member of the batch.
    bool equal(std::size_t k, std::size_t s) const {
        if (r.size() != batch * h_r * n || z.size() != batch * h_z * n) {
            return false;
        }
        for (std::size_t b = 0; b < batch; ++b) {
            const auto first = r.begin() + std::ptrdiff_t((b * h_r + k) * n);
            if (!std::equal(first, first + std::ptrdiff_t(n),
                            z.begin() + std::ptrdiff_t((b * h_z + s) * n))) {
                return false;
            }
        }
        return true;
    }
};

/// Per copied generator of R a generator of Z that equals it and that no other one took, else -1;
/// equal generators are interchangeable.
std::vector<int64_t> aux_originals(const Zonotope &R, const Zonotope &Z,
                                   const std::vector<char> &copied) {
    const Rows rows(R, Z);
    std::vector<int64_t> source(copied.size(), -1);
    std::vector<char> taken(rows.h_z, 0);
    std::size_t next = 0;
    for (std::size_t k = 0; k < source.size(); ++k) {
        // most methods keep the order, so the search goes on behind the last match
        for (std::size_t i = 0; copied[k] && i < rows.h_z; ++i) {
            const std::size_t s = (next + i) % rows.h_z;
            if (!taken[s] && rows.equal(k, s)) {
                source[k] = int64_t(s);
                taken[s] = 1;
                next = s + 1;
                break;
            }
        }
    }
    return source;
}


// Lists -------------------------------------------------------------------------------------------

/// The identifiers of Z as a list, none for each of its generators if it has none.
IdList aux_list(const Zonotope &Z) {
    IdList out(std::size_t(Z.nr_generators()));
    if (Z.has_ids()) {
        std::copy(Z.ids().begin(), Z.ids().end(), out.begin());
    }
    return out;
}

/// h identifiers: those of the list, each once, and new ones for the rest.
std::vector<int64_t> aux_filled(const IdList &id, std::size_t h) {
    std::vector<int64_t> out(h, 0);
    std::vector<std::size_t> open;
    std::set<int64_t> used;
    for (std::size_t k = 0; k < h; ++k) {
        if (k < id.size() && id[k] && used.insert(*id[k]).second) {
            out[k] = *id[k];
        } else {
            open.push_back(k);
        }
    }
    const std::vector<int64_t> fresh = priv_draw_ids(int64_t(open.size()));
    for (std::size_t i = 0; i < open.size(); ++i) {
        out[open[i]] = fresh[i];
    }
    return out;
}

/// The identifiers of the sources, none where source is -1.
IdList aux_of_sources(const Zonotope &Z, const std::vector<int64_t> &source) {
    IdList id(source.size());
    for (std::size_t k = 0; k < source.size(); ++k) {
        if (source[k] >= 0) {
            id[k] = Z.ids()[std::size_t(source[k])];
        }
    }
    return id;
}

/// The identifiers that both sets have at the positions below common.
IdList aux_agreed(const Zonotope &Z1, const Zonotope &Z2, int64_t common) {
    const IdList id1 = aux_list(Z1), id2 = aux_list(Z2);
    IdList id(static_cast<std::size_t>(common));
    for (std::size_t k = 0; k < id.size(); ++k) {
        if (id1[k] == id2[k]) {
            id[k] = id1[k];
        }
    }
    return id;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Identifiers of one list -------------------------------------------------------------------------

Zonotope priv_set_ids(Zonotope R, const IdList &id) {
    // 1. the listed identifiers, new ones for the rest
    std::vector<int64_t> out = aux_filled(id, std::size_t(R.nr_generators()));
    // 2. kept beside the generators
    ZonotopeIds::set(R, std::make_shared<const std::vector<int64_t>>(std::move(out)));
    return R;
}

Zonotope priv_fresh_ids(Zonotope R) {
    // 1. nothing listed
    return priv_set_ids(std::move(R), {});
}

Zonotope priv_untied(Zonotope R, bool tied) {
    // 1. nothing of the factors is left
    return tied ? priv_fresh_ids(std::move(R)) : R;
}

Zonotope priv_require_ids(Zonotope R, const Zonotope &Z) {
    // 1. a result without identifiers of a set with them
    const bool missing = Z.has_ids() && !R.has_ids();
    return priv_untied(std::move(R), missing);
}


// Identifiers of the sets -------------------------------------------------------------------------

Zonotope priv_keep_ids(Zonotope R, const Zonotope &Z) {
    // 1. the same list, shared
    ZonotopeIds::set(R, ZonotopeIds::of(Z));
    return R;
}

Zonotope priv_lead_ids(Zonotope R, const Zonotope &Z) {
    // 1. the list of Z, new ones after it
    return Z.has_ids() ? priv_set_ids(std::move(R), aux_list(Z)) : R;
}

Zonotope priv_joined_ids(Zonotope R, const Zonotope &Z1, const Zonotope &Z2) {
    // 1. the list of Z1, new ones for its missing entries and for all of Z2
    return Z1.has_ids() || Z2.has_ids() ? priv_set_ids(std::move(R), aux_list(Z1)) : R;
}

ZonotopeIds::Ptr priv_joined_list(const Zonotope &Z1, const Zonotope &Z2) {
    // 1. the list of Z1, new ones for its missing entries and for all of Z2
    const std::size_t h = std::size_t(Z1.nr_generators() + Z2.nr_generators());
    return std::make_shared<const std::vector<int64_t>>(aux_filled(aux_list(Z1), h));
}

Zonotope priv_source_ids(Zonotope R, const Zonotope &Z, const std::vector<int64_t> &source) {
    // 1. the identifier of each source
    return Z.has_ids() ? priv_set_ids(std::move(R), aux_of_sources(Z, source)) : R;
}

Zonotope priv_paired_ids(Zonotope R, const Zonotope &Z1, const Zonotope &Z2, int64_t common) {
    // 1. the identifiers that both sets have at a position
    const bool tied = Z1.has_ids() || Z2.has_ids();
    return tied ? priv_set_ids(std::move(R), aux_agreed(Z1, Z2, common)) : R;
}


// Copies of generators ----------------------------------------------------------------------------

Zonotope priv_copied_ids(Zonotope R, const Zonotope &Z, int64_t q) {
    // 1. the leading generators are the copies
    if (!Z.has_ids()) {
        return R;
    }
    // 2. as a mask
    const std::vector<char> copied(std::size_t(q < 0 ? R.nr_generators() : q), 1);
    return priv_copied_ids(std::move(R), Z, copied);
}

Zonotope priv_copied_ids(Zonotope R, const Zonotope &Z, const std::vector<char> &copied) {
    // 1. nothing to pass on
    if (!Z.has_ids()) {
        return R;
    }
    // 2. the original of each copy
    const std::vector<int64_t> source = aux_originals(R, Z, copied);
    return priv_source_ids(std::move(R), Z, source);
}

std::vector<char> priv_same_rows(const Tensor &A, const Tensor &B) {
    // 1. the entries of both
    const std::vector<double> a = A.detach().data(), b = B.detach().data();
    // 2. row by row
    std::vector<char> same(std::size_t(A.size(-2)), 1);
    // 3. a differing entry marks its row
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!(a[i] == b[i])) {
            same[i / std::size_t(A.size(-1))] = 0;
        }
    }
    // 4. result
    return same;
}

Zonotope priv_kept_and_box(const Zonotope &Z, const Tensor &kept, const Tensor &box) {
    // 1. the kept generators are copies, those of the box new
    return priv_copied_ids({Z.center(), priv_stack_rows(kept, box)}, Z, kept.size(-2));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
