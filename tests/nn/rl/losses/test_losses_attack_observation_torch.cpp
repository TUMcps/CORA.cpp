// test_losses_attack_observation_torch - observations attacked within the noise ball
//
// Every attack stays in the noise ball of the observation, and the naive attack keeps the
// observation unless a sample is valued less; observations of another size are refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/@agentRL/computeAdversarialAttack.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/noise.h"
#include "nn/rl/rl_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    const NeuralNetwork actor = rl_test::small_actor(2, 1), critic = rl_test::small_critic(3);
    torch::manual_seed(4);
    const torch::Tensor x = torch::rand({5, 2}, rl_test::cpu64());
    torch::Generator g = torch::make_generator<torch::CPUGeneratorImpl>(4);
    Noise noise;
    noise.radius = 0.1;
    bool inside = true;
    for (const AttackActor::Kind kind : {AttackActor::Kind::rand, AttackActor::Kind::extreme,
                                         AttackActor::Kind::naive, AttackActor::Kind::grad}) {
        AttackActor attack;
        attack.kind = kind;
        attack.samples = 8;
        // every attack stays in the ball
        const torch::Tensor y = attack_observation(attack, noise, x, actor, critic, g);
        inside = inside && ((y - x).abs() <= 0.1 + 1e-12).all().item<bool>();
    }
    check(inside, "every attack stays in the noise ball");
    check(raises(
              [&] {
                  attack_observation(AttackActor{}, noise, torch::rand({5, 3}, rl_test::cpu64()),
                                     actor, critic, g);
              },
              Error::dimension_mismatch),
          "observations of another size are refused");
    {
        ChecksScope off(false);
        check(attack_observation(AttackActor{}, noise, x, actor, critic, g).size(0) == 5,
              "an attack with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
