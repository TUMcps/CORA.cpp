// priv_verify_zonotack - the bounding "conzonotope" (CORA's verify): its class and its parts
//
// ConZonotopeBounding is CORA's verify (ICLR 2026, Algorithm 1) on the batched zonotopes of
// priv_zono_batch: priv_verify_zonotack.cpp has CORA's loop (the check, the falsification, the
// splits, the refinement of Prop. 2), priv_verify_phase2.cpp, priv_verify_relu_bab.cpp and
// priv_verify_heuristics.cpp the CORA.cpp-only parts that the options switch on (zonotope-alpha's
// slopes, CROWN's bounds, crown-bab; the dual certificate and relu-bab; the look-ahead split). The
// timer of a step, the children, the split rows and the artifacts of a batch are their shared
// parts.
//
// See also: priv_verify_zonotack.cpp, priv_verify_phase2.cpp, priv_verify.h
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Opus 5.5
// Written:       03-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the loop of CORA's verify, apart from its entry and its problem
// CORA.cpp: coracpp/neuralNetwork/verify_loop

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "global/tensor/device_memory.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cora::nn {
// The rows of a batch -----------------------------------------------------------------------------

/// The tensor x with its rows at the sorted indices `rows` replaced by those of v.
Tensor priv_put_rows(const Tensor &x, const std::vector<int64_t> &rows, const Tensor &v);

/// The flat indices of the set entries of a 0/1 tensor.
std::vector<int64_t> priv_where(const Tensor &mask);

/// Registers the bounding "zonotope-alpha" (priv_verify_phase2.cpp).
void priv_register_zonotope_alpha();


// The parts of a batch ----------------------------------------------------------------------------

/// The children of a batch: the intervals, their cases and their split ids.
struct Children {
    Tensor x, r, cases, splits;
};

/// The constraints of the splits: rows (B, ps, q), offsets (B, ps, pieces - 1), the signed-to-be
/// neuron ids (B, ps; 0 for none), the dummy flags (B, ps) and the input's error radius at a
/// split neuron (B, ps), which raises the rows of a remembered split.
struct SplitRows {
    Tensor rows, offsets, ids, dummy, raise;
};

/// What one batch needs: the sensitivity, the input zonotope, the recorded propagation.
struct Artifacts {
    bool has_sens = false;
    ZonoSensitivity sens;
    ZonoInput in;
    ZonoPropagation out;
    Tensor input_grad;
};

/// Adds the seconds of its scope to a stat (the time of each step of a batch).
class StepTimer {
  public:
    StepTimer(std::map<std::string, double> *stats, const char *name)
        : stats_(stats), name_(name), started_(now_seconds()) {}
    /// Also the device's peak so far at the step's end, as name's "_seconds" with "_peak_mib".
    StepTimer(std::map<std::string, double> *stats, const char *name, Device device);
    ~StepTimer() {
        if (!stats_) {
            return;
        }
        (*stats_)[name_] += now_seconds() - started_;
        const int64_t peak = peak_ ? device_memory(device_).peak : -1;
        if (peak < 0) {
            return;
        }
        std::string key = name_;
        key = key.substr(0, key.rfind("_seconds")) + "_peak_mib";
        (*stats_)[key] = std::max((*stats_)[key], double(peak) / 1048576.0);
    }
    StepTimer(const StepTimer &) = delete;
    StepTimer &operator=(const StepTimer &) = delete;

  private:
    std::map<std::string, double> *stats_;
    const char *name_;
    double started_;
    Device device_;
    bool peak_ = false;
};


// The bounding ------------------------------------------------------------------------------------

/// CORA's verify: the zonotopes of priv_zono_batch, refined in the latent space.
class ConZonotopeBounding : public Bounding {
  public:
    /// alpha: the check also optimizes the ReLU slopes (the bounding "zonotope-alpha").
    explicit ConZonotopeBounding(const NnVerifyOptions &o, bool alpha = false)
        : o_(o), alpha_(alpha) {}

    bool prepare(NnProblem &problem) override;
    std::string branch_and_bound(NnProblem &problem, double deadline,
                                 std::map<std::string, double> &stats,
                                 AttackResult &found) override;

    /// The zonotack candidates of the intervals (x, r) of the cases, unrefined (the attack).
    bool zonotack_attack(NnProblem &problem, AttackResult &found);

  private:
    struct Step {
        bool found = false;
        Children children;
        int64_t verified = 0;           ///< the sum of the next three
        int64_t check_verified = 0;     ///< intervals of the batch the check decides
        int64_t empty_children = 0;     ///< children the refinement leaves empty
        int64_t point_children = 0;     ///< point children, checked and dropped
        int64_t beyond_side = 0;        ///< sets dropped as empty: beyond a side they hold
        int64_t nonfinite_children = 0; ///< children beyond the float range, dropped unresolved
    };

    // the steps of one batch
    Step aux_iteration(const Tensor &xi, const Tensor &ri, const Tensor &ci, const Tensor &si);
    Tensor aux_margins(const ZonoPropagation &out) const;
    Tensor aux_excluded(const ZonoPropagation &out, const Tensor &cases) const;
    Tensor aux_excluded_lower(const Tensor &lower, const Tensor &cases) const;
    Tensor aux_dual_margins(const ZonoPropagation &out, const Tensor &si) const;
    Tensor aux_crown_alpha_excluded(const Tensor &xi, const Tensor &ri, const Tensor &ci,
                                    const Tensor &si, const Tensor &excluded) const;
    // CROWN's bound on the rows the zonotope left open
    std::vector<int64_t> aux_open_rows(const Tensor &excluded) const;
    Tensor aux_crown_lower(const ZonoPropagation &out, const Tensor &xi, const Tensor &ri,
                           const Tensor &si, const Tensor &lower, const Tensor &excluded,
                           bool alpha) const;
    std::vector<int64_t> aux_near(const std::vector<int64_t> &open, const Tensor &gap) const;
    // the CORA.cpp-only parts of the check: CROWN's layer bounds, the optimized slopes, the dual
    void aux_backward_lower(const ZonoPropagation &out, const Tensor &xi, const Tensor &ri,
                            const Tensor &ci, const Tensor &si, Tensor &lower);
    void aux_check_crown(const ZonoInput &in, const Tensor &xi, const Tensor &ri, const Tensor &si,
                         ZonoPropagation &out);
    void aux_optimize(const Tensor &xi, const Tensor &ri, const Tensor &ci, const Tensor &si,
                      const Tensor &gap, Tensor &excluded, std::vector<int64_t> &open);
    Tensor aux_gap(const ZonoPropagation &out, const Tensor &lower, const Tensor &excluded) const;
    Tensor aux_alpha_excluded(const Tensor &xi, const Tensor &ri, const Tensor &ci,
                              const Tensor &si, const Tensor &excluded,
                              std::vector<Tensor> *slopes = nullptr, int64_t steps = -1,
                              const ZonoBounds *bounds = nullptr) const;
    // the ReLU-split branch and bound on a frozen zonotope (refinement_method "relu-bab")
    void aux_relu_bab_alpha(const Tensor &xi, const Tensor &ri, const Tensor &ci, const Tensor &si,
                            const ZonoInput &in, const ZonoBounds *given, Tensor &excluded,
                            ZonoPropagation &out);
    std::string aux_relu_bab(NnProblem &problem, std::map<std::string, double> &stats);
    // the ReLU-split branch and bound with CROWN's node bound (refinement_method "crown-bab")
    std::string aux_crown_bab(NnProblem &problem, std::map<std::string, double> &stats);
    // their parts: interval i's center, radius and case; the options; the open polytopes; the roots
    std::tuple<Tensor, Tensor, Tensor> aux_box(const NnProblem &problem, int64_t i) const;
    CrownBabOptions aux_crown_bab_options(const NnProblem &problem) const;
    /// affine-bab's one-row polytopes (their place in the slopes' rows), their slopes per ReLU
    /// layer (rows, n) (empty: the chords') and the table of the last one.
    struct AffineSlopes {
        std::map<int64_t, int64_t> index;
        std::vector<Tensor> slopes;
        AffineTable table;
    };
    /// The slopes of the open one-row polytopes' affine forms; false: no affine form (another
    /// activation, no such polytope, out of memory).
    bool aux_affine_slopes(const ZonoPropagation &out, const ZonoBounds &bounds, const Tensor &xi,
                           const Tensor &ri, const std::vector<int64_t> &open,
                           const CrownBabOptions &co, std::map<std::string, double> &stats,
                           AffineSlopes &lines) const;
    std::vector<int64_t> aux_open_polytopes(const ZonoPropagation &out,
                                            const Tensor &excluded) const;
    std::vector<int64_t> aux_crown_bab_roots(const ZonoPropagation &out, const ZonoBounds &bounds,
                                             const Tensor &xi, const Tensor &ri,
                                             const std::vector<int64_t> &open,
                                             const CrownBabOptions &co,
                                             const CrownBabSearch *search,
                                             std::map<std::string, double> &stats) const;
    // relu-bab's root slots, its CROWN bounds and its nodes
    void aux_relu_bab_slots(NnProblem &problem, const Tensor &xi, const Tensor &ri,
                            std::map<std::string, double> &stats);
    /// The problem's net of gens input generators and `slots` per layer, rounding as the options
    /// say.
    ZonoNet aux_new_net(double gens, double slots, const std::string &order) const;
    std::unique_ptr<ZonoNet> aux_root_net(double gens, const std::vector<int64_t> &per) const;
    /// Every interval by one unrecorded zonotope: a generator per moved input, a slot per neuron
    /// with an error (lean_root_check); true: every interval's polytopes are excluded.
    bool aux_lean_root(const NnProblem &problem, std::map<std::string, double> &stats) const;
    bool aux_shrink_root();
    void aux_relu_bab_crown(const Tensor &xi, const Tensor &ri, const Tensor &si,
                            ZonoPropagation &out, ZonoBounds &bounds,
                            std::map<std::string, double> &stats) const;
    int aux_relu_bab_polytope(NnProblem &problem, int64_t p, const ZonoPropagation &out,
                              const ZonoInput &in, const PrivSplitTable &table,
                              const std::vector<int64_t> &order, const Tensor &ci,
                              std::map<std::string, double> &stats);
    Artifacts aux_artifacts(const Tensor &xi, const Tensor &ri, const Tensor &si) const;
    Tensor aux_input_dims(const Tensor &xi, const Tensor &ri, const Artifacts &art) const;
    std::pair<Tensor, Tensor> aux_zonotack_candidates(const Tensor &cx, const Tensor &Gx,
                                                      const ZonoPropagation &out,
                                                      const Tensor &cases,
                                                      const Tensor &excluded) const;
    bool aux_falsify(const Tensor &xi, const Tensor &ri, const Tensor &ci, const Artifacts &art,
                     const Tensor &excluded);
    // the constraints and the refinement
    SplitRows aux_split_constraints(const Tensor &xi, const Tensor &ri, const Tensor &ci,
                                    const Tensor &si, const Artifacts &art) const;
    Tensor aux_look_ahead(const Tensor &xi, const Tensor &ri, const Tensor &ci, const Tensor &si,
                          const Artifacts &art, const Tensor &score, int64_t k) const;
    std::pair<Tensor, Tensor> aux_relu_constraints(const Tensor &si, const Artifacts &art) const;
    /// The refined children, and how many were empty and how many beyond the float range.
    std::tuple<Children, int64_t, int64_t> aux_refine(const Tensor &ci, const Tensor &si,
                                                      const Artifacts &art, const Tensor &excluded,
                                                      const SplitRows &split, const Tensor &At,
                                                      const Tensor &bt);
    /// The bounds of the factors of each child, and its state: 1 empty, 2 not a number, else 0.
    std::tuple<Tensor, Tensor, Tensor>
    aux_bound_children(const Tensor &cy, const Tensor &Gy, const Tensor &dry, const Tensor &C,
                       const Tensor &d, const std::vector<int64_t> &member, int64_t children);
    Children aux_naive_children(const Tensor &xi, const Tensor &ri, const Tensor &ci,
                                const Artifacts &art) const;
    std::vector<int64_t> aux_pop(int64_t size) const;
    bool aux_back_off();
    /// A budget at most kFreeShare of what the device has free now (on the CPU: the budget).
    int64_t aux_free_share(int64_t budget) const;
    /// Fewer error slots, then fewer input generators, until one set of `elements` entries per
    /// generator fits the memory budget (CORA.cpp's; the rest goes to the interval center).
    void aux_fit_memory(const NnProblem &problem, int64_t elements);
    /// Whether the deadline passed; it stays passed (the batch then stays open).
    bool aux_late() {
        timed_out_ = timed_out_ || now_seconds() >= deadline_;
        return timed_out_;
    }
    std::string aux_heuristic_or_none(const std::string &name, bool used) const {
        return used && name != "none" ? name : "";
    }

    NnVerifyOptions o_;
    bool alpha_ = false;
    // the problem, the network and the polytopes as rows
    NnProblem *problem_ = nullptr;
    std::unique_ptr<ZonoNet> net_;
    Tensor A_, b_, AT_, abs_at_, abs_a_, real_row_, poly_case_;
    int64_t P_ = 0, K_ = 0, n_relu_ = 0, batch_ = 1;
    double slot_budget_ = -1;     ///< the error slots per layer the memory budget left (-1: all)
    double init_gen_budget_ = -1; ///< the input generators it left (-1: as the options say)
    // the ReLU splits' root net: its input generators (-1: none), their least, its slots
    double root_gens_ = -1, root_floor_ = -1;
    std::vector<int64_t> root_per_;
    double deadline_ = std::numeric_limits<double>::infinity();
    mutable bool planes_ =
        false; ///< the root's layer bounds hold the products' operands (their planes)
    bool timed_out_ = false;
    AttackResult *found_ = nullptr;
    std::map<std::string, double> *stats_ = nullptr;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
