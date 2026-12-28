// markov_chain - Markov chains that abstract a dynamic system over a partition of its states
//
//           p(k + 1) = T(u) p(k)
//
// The states of the chain are the cells of a partition, 0, ..., N-1, and the outside, which is
// never left. A probability of the states is a vector (N + 1): the outside first, then the cells,
// as Partition::exact_intersecting_cells returns it. For every input u of a finite set, column j of
// T(u) holds the probabilities after one time step from state j, and column j of OT(u) their mean
// over the step. build estimates a column by runs, build_reach by reachable sets.
//
// Syntax:
//           MarkovChain chain(field);
//           MarkovChain chain(field, T, OT);
//
// Inputs:
//           field - the partition of the states, of N cells
//           T - the transition matrices (N + 1, N + 1) of every input; optional, default: none
//           OT - the matrices of the mean over the step of every input; optional, default: none
//
// Outputs:
//           chain - the Markov chain, without transitions if none are given
//
// See also: cora/dynamics/partition/partition.h, cora/global/plot/density.h
//
// References:
//    [1] M. Althoff. "Reachability analysis and its application to the safety assessment of
//        autonomous cars", Dissertation, TU Muenchen, 2010, chapters 4 and 5.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/markovchain.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/display.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {
// Problems and Results ----------------------------------------------------------------------------

/// What simulate is asked: the start, how the inputs change, and the number of steps.
struct MarkovProblem {
    /// The probability of the states at the start (N + 1).
    Tensor initial_probability;
    /// The probability of the inputs in the first step (m).
    Tensor initial_inputs;
    /// The probability of the inputs that is aimed at in every step (m); default: uniform.
    std::optional<Tensor> free_inputs = std::nullopt;
    /// The largest share of every input in every state, (N + 1, m) for all steps or
    /// (steps, N + 1, m); default: no limit.
    std::optional<Tensor> input_limits = std::nullopt;
    /// How freely the input changes: input i follows j with the weight 1 / ((i - j)^2 + gamma).
    double gamma = 0.2;
    /// The number of steps.
    int64_t steps = 0;
};

/// The probabilities of the pairs of state and input, one matrix (N + 1, m) per time.
struct MarkovDistributions {
    /// At the start and at the end of every step.
    std::vector<Tensor> time_point;
    /// The mean over every step.
    std::vector<Tensor> time_interval;
};

/// The chain of the pairs of state and input; the pair of state j and input u is j m + u.
struct JointChain {
    /// The transitions at the end of a step, without a change of the input.
    SparseMatrix T;
    /// The transitions over a step.
    SparseMatrix OT;
    /// The change of the input at the end of a step.
    SparseMatrix gamma;
    /// The sum over the inputs, from the pairs to the states.
    SparseMatrix projection;
};


// The Markov Chain --------------------------------------------------------------------------------

/// A Markov chain over the cells of a partition and the outside, with a finite set of inputs.
class MarkovChain {
  private:
    // Data ----------------------------------------------------------------------------------------

    /// The nonzero entries of a column: the state and its probability, the states ascending.
    using Column = std::vector<std::pair<int64_t, double>>;

    /// The columns of the two matrices of an input, one per state.
    struct Transitions {
        std::vector<Column> T, OT;
    };

    Partition field_;                 ///< the partition of the states
    std::vector<Transitions> inputs_; ///< the transitions of every input

  public:
    // Construction --------------------------------------------------------------------------------

    /// A chain over the cells of a partition, whose transitions build and build_reach fill in.
    explicit MarkovChain(Partition field);

    /// The chain of the matrices of every input.
    MarkovChain(Partition field, const std::vector<SparseMatrix> &T,
                const std::vector<SparseMatrix> &OT);


    // Basic ---------------------------------------------------------------------------------------

    /// The partition of the states.
    const Partition &field() const noexcept { return field_; }

    /// The number of states, the outside among them.
    int64_t nr_of_states() const { return field_.nr_of_cells() + 1; }

    /// The number of inputs.
    int64_t nr_of_inputs() const noexcept { return int64_t(inputs_.size()); }

    /// The transitions of the input u at the end of a step (N + 1, N + 1).
    SparseMatrix T(int64_t input) const;

    /// The transitions of the input u over a step (N + 1, N + 1).
    SparseMatrix OT(int64_t input) const;


    // Operations ----------------------------------------------------------------------------------

    /// Sets the transitions of an input from a cell to the shares of the points in the cells:
    /// `ends` (K, n) at the end of the step, `during` (L, n) over it.
    void build(const Tensor &ends, const Tensor &during, int64_t input, int64_t cell);

    /// build for a road: `cell` is in the first segment of the first dimension (the position) and
    /// the columns of the other positions are copies shifted along; what passes the end is outside.
    void build4road(const Tensor &ends, const Tensor &during, int64_t input, int64_t cell);

    /// build_reach for a road, the columns copied along the positions as in build4road.
    void build4road_reach(const std::vector<ReachSet<>> &R, int64_t input, int64_t cell,
                          const std::optional<std::vector<double>> &weights = std::nullopt);

    /// The same from the reachable sets of the cell, one result per branch of a hybrid automaton,
    /// by their volume in the cells; `weights` are the shares of the branches.
    void build_reach(const std::vector<ReachSet<>> &R, int64_t input, int64_t cell,
                     const std::optional<std::vector<double>> &weights = std::nullopt);

    /// The block that operator<< prints.
    std::string display() const;

    /// The chain as data, for display and JSON.
    Record record() const;

    /// The probabilities of a known path: box k around the row k of `points` (steps + 1, n), of the
    /// radius `radius` (n), and over step k the box around both ends; `inputs` are those applied.
    MarkovDistributions follow(const Tensor &points, const Tensor &radius,
                               const std::vector<int64_t> &inputs) const;

    /// The probability of the states (N + 1) of a point spread evenly over the set S.
    Tensor initial_probability(const sets::ContSet &S) const;

    /// The chain of the pairs of state and input, whose inputs change as gamma says.
    JointChain joint(double gamma) const;

    /// The probability of the segments of dimension `dim` (s), for p of the states (N + 1) or of
    /// the pairs (N + 1, m); without the outside.
    Tensor marginal(const Tensor &p, int64_t dim) const;

    /// The mean of dimension `of` in every segment of dimension `along`, over all p; 0 where the
    /// probability is 0.
    Tensor mean_along(const std::vector<Tensor> &p, int64_t of, int64_t along) const;

    /// The chain whose step is `factor` steps of this one, with the input held.
    MarkovChain stretch(int64_t factor) const;


    // Simulation ----------------------------------------------------------------------------------

    /// The probabilities of the pairs of state and input over the steps.
    MarkovDistributions simulate(const MarkovProblem &problem) const;

  private:
    // Private -------------------------------------------------------------------------------------

    /// The transitions of the input u, which are created if there are fewer inputs.
    Transitions &transitions(int64_t input);

    /// Copies the columns of the cell to the cells of the same velocity further along the road.
    void copy_along_road(int64_t input, int64_t cell);
};

/// Prints the block of the chain (display).
std::ostream &operator<<(std::ostream &out, const MarkovChain &chain);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
