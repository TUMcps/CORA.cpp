// priv_crown_planes - the products' planes of crown-bab's passes
//
// A product layer's plane per row mixes the set's line with McCormick's planes; the mix and the
// side follow projected Adam steps at the root. No CORALean theorem covers these planes.
//
// See also: priv_crown_bab.cpp, priv_zono_batch.h

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA has no crown-bab
// CORA.cpp: coracpp/neuralNetwork/crown_product_planes

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace cora::nn {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// priv_tune_planes.
void aux_tune_planes(const ZonoNet &net, const Tensor &x, int64_t K, const Tensor &slopes,
                     const CrownBabOptions &o, const std::function<bool()> &late,
                     const PrivPlanePass &pass, std::vector<Tensor> &mix_out,
                     std::vector<Tensor> &side_out, std::map<std::string, double> &stats) {
    // the product layers: mix 0 (the set's line), side 1/2
    const std::size_t L = net.W.size();
    std::vector<Tensor> mix(L), side(L), m_m1(L), m_m2(L), s_m1(L), s_m2(L);
    bool any = false;
    for (std::size_t k = 0; k < L; ++k) {
        if (net.activations[k] != Activation::product) {
            continue;
        }
        mix[k] = x.full_like({1, K, net.widths[k] / 2}, o.product_start);
        side[k] = mix[k] * 0.0 + 0.5;
        any = true;
    }
    if (!any) {
        return;
    }
    const double started = now_seconds();
    std::vector<Tensor> a1{slopes}, a_m1(1), a_m2(1), best_mix = mix, best_side = side;
    Tensor best;
    for (int64_t t = 0; t <= o.product_steps; ++t) {
        // one root pass at these planes and slopes; each row keeps the planes of its best bound
        Tensor g_a1;
        std::vector<Tensor> gm, gs;
        const bool more = t < o.product_steps && !late();
        const Tensor value = pass(mix, side, a1[0], more ? &g_a1 : nullptr, more ? &gm : nullptr,
                                  more ? &gs : nullptr);
        const Tensor up = best.defined() ? value.greater(best).reshape({1, K, 1}) : Tensor();
        if (t == 0) {
            stats["crown_bab_planes_before"] = value.max(1).item();
        }
        for (std::size_t k = 0; k < L && up.defined(); ++k) {
            if (!mix[k].defined()) {
                continue;
            }
            best_mix[k] = Tensor::where(up, mix[k], best_mix[k]);
            best_side[k] = Tensor::where(up, side[k], best_side[k]);
        }
        best = best.defined() ? best.maximum(value) : value;
        if (!more) {
            break;
        }
        // projected Adam on the planes and the lower slopes, all in [0, 1]
        const std::vector<Tensor> g_a{g_a1};
        priv_adam_slopes(a1, a_m1, a_m2, g_a, t + 1, o.alpha_step);
        priv_adam_slopes(mix, m_m1, m_m2, gm, t + 1, o.product_step);
        priv_adam_slopes(side, s_m1, s_m2, gs, t + 1, o.product_step);
    }
    // the best planes
    mix_out = best_mix;
    side_out = best_side;
    stats["crown_bab_planes_after"] = best.max(1).item();
    stats["crown_bab_planes_seconds"] += now_seconds() - started;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The planes --------------------------------------------------------------------------------------

void priv_set_planes(ZonoBackward &opt, std::vector<Tensor> &mix, std::vector<Tensor> &side,
                     DType dtype, std::vector<Tensor> *gm, std::vector<Tensor> *gs) {
    // 1. the planes in the pass's dtype
    for (std::vector<Tensor> *v : {&mix, &side}) {
        for (Tensor &t : *v) {
            if (t.defined()) {
                t = t.to(dtype);
            }
        }
    }

    // 2. handed to the pass, where there are planes
    if (!mix.empty()) {
        opt.product_mix = &mix;
        opt.product_side = &side;
        opt.g_product_mix = gm;
        opt.g_product_side = gs;
    }
}

void priv_tune_planes(const ZonoNet &net, const Tensor &x, int64_t K, const Tensor &slopes,
                      const CrownBabOptions &o, const std::function<bool()> &late,
                      const PrivPlanePass &pass, std::vector<Tensor> &mix_out,
                      std::vector<Tensor> &side_out, std::map<std::string, double> &stats) {
    // 1. the steps and the best planes of each row
    aux_tune_planes(net, x, K, slopes, o, late, pass, mix_out, side_out, stats);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
