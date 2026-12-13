// agent_label - the name of an agent's training in the plots
//
// PA-PC, Random, Extreme, Naive, Grad, SA-PC, SA-SC-omega=0 or SA-SC-omega=0.5: the point or set
// actor, the attack, the point or set critic.
//
// Syntax:
//           std::string s = agent_label(agent);
//
// Inputs:
//           agent - an agent
//
// Outputs:
//           s - the label: the name of the attack for an AttackActor, "SA-PC" for a set-based actor
//             with a point critic, "SA-SC-omega=0" or "SA-SC-omega=0.5" with a set critic by its
//             omega, "PA-PC" for a point actor
//
// See also: compare_agents, cora/nn/rl/evaluate.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA writes the labels in place in compareAgents

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/evaluate.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/critic_options.h"

#include "cora/global/error.h"

#include <string>
#include <variant>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The label of an attack by its kind.
std::string aux_attack_label(AttackActor::Kind kind) {
    switch (kind) {
    case AttackActor::Kind::rand:
        return "Random";
    case AttackActor::Kind::extreme:
        return "Extreme";
    case AttackActor::Kind::naive:
        return "Naive";
    case AttackActor::Kind::grad:
        return "Grad";
    }
    CORA_FAIL(Error::wrong_value, "the attack is not one of the known ones");
}

/// The label of a set-based actor by its critic and omega.
std::string aux_set_label(const SetActor &set, bool set_critic) {
    if (!set_critic) {
        return "SA-PC";
    }
    return set.omega == 0 ? "SA-SC-omega=0" : "SA-SC-omega=0.5";
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string agent_label(const Agent &agent) {
    // 1. the method of the actor
    const ActorMethod &actor = agent.options().actor.method;
    // 2. the label names the method of the critic
    const bool set_critic = std::holds_alternative<SetCritic>(agent.options().critic.method);
    // 3. an attack: its kind
    if (const auto *attack = std::get_if<AttackActor>(&actor)) {
        return aux_attack_label(attack->kind);
    }
    // 4. a set-based actor: its critic and omega
    if (const auto *set = std::get_if<SetActor>(&actor)) {
        return aux_set_label(*set, set_critic);
    }
    // 5. a point-based actor
    return "PA-PC";
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
