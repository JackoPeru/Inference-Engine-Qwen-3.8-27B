#include "sampling.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {
void require(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

int draw(const std::vector<float>& logits, pp2sampling::Config config,
         pp2sampling::State& state) {
  int token = -1;
  std::string error;
  require(pp2sampling::select(logits, config, state, token, error),
          error.empty() ? "selection failed" : error.c_str());
  return token;
}
}

int main() {
  const std::vector<float> tied{2.f, 2.f, 1.f};
  pp2sampling::Config greedy;
  pp2sampling::State greedy_state;
  require(draw(tied, greedy, greedy_state) == 0,
          "temperature=0 keeps first-index tie behavior");

  const std::vector<float> logits{2.f, 1.f, 0.f};
  pp2sampling::Config seeded;
  seeded.temperature = 1.0;
  seeded.seed = 42;
  pp2sampling::State one;
  pp2sampling::State same;
  for (int i = 0; i < 256; ++i)
    require(draw(logits, seeded, one) == draw(logits, seeded, same),
            "same seed yields identical token stream");

  pp2sampling::Config top_k_then_top_p = seeded;
  top_k_then_top_p.top_k = 2;
  top_k_then_top_p.top_p = 0.7;
  pp2sampling::State filter_state;
  require(draw(logits, top_k_then_top_p, filter_state) == 0,
          "top-k filters before nucleus threshold");

  pp2sampling::Config nucleus = seeded;
  nucleus.top_p = 0.5;
  pp2sampling::State nucleus_state;
  require(draw(logits, nucleus, nucleus_state) == 0,
          "top-p retains smallest prefix crossing probability threshold");

  pp2sampling::Config top_k = seeded;
  top_k.top_k = 1;
  pp2sampling::State top_k_state;
  for (int i = 0; i < 32; ++i)
    require(draw(logits, top_k, top_k_state) == 0,
            "top-k=1 is deterministic");

  pp2sampling::Config uniform;
  uniform.temperature = 1.0;
  uniform.seed = 7;
  const std::vector<float> equal{0.f, 0.f};
  pp2sampling::State distribution_state;
  int first = 0;
  constexpr int draws = 20000;
  for (int i = 0; i < draws; ++i)
    first += draw(equal, uniform, distribution_state) == 0;
  const double fraction = static_cast<double>(first) / draws;
  require(fraction > 0.48 && fraction < 0.52,
          "equal logits produce a near-uniform distribution");

  const std::vector<float> three_to_one{1.0986123f, 0.0f};
  pp2sampling::State softmax_state;
  int heavier = 0;
  for (int i = 0; i < draws; ++i)
    heavier += draw(three_to_one, uniform, softmax_state) == 0;
  const double heavier_fraction = static_cast<double>(heavier) / draws;
  require(heavier_fraction > 0.72 && heavier_fraction < 0.78,
          "softmax preserves a 3:1 probability ratio");

  const std::vector<float> invalid_logits{
      0.f, std::numeric_limits<float>::quiet_NaN()};
  int token = -1;
  std::string error;
  require(!pp2sampling::select(invalid_logits, greedy, greedy_state, token, error),
          "greedy rejects non-finite logits");
  require(error.find("non-finite logit") != std::string::npos,
          "non-finite rejection reports cause");

  for (double bad_temperature : {-0.1, 2.01,
                                std::numeric_limits<double>::infinity()}) {
    pp2sampling::Config bad = seeded;
    bad.temperature = bad_temperature;
    error.clear();
    require(!pp2sampling::select(logits, bad, greedy_state, token, error),
            "invalid temperature rejected");
  }
  for (double bad_top_p : {0.0, 1.01,
                           std::numeric_limits<double>::quiet_NaN()}) {
    pp2sampling::Config bad = seeded;
    bad.top_p = bad_top_p;
    error.clear();
    require(!pp2sampling::select(logits, bad, greedy_state, token, error),
            "invalid top-p rejected");
  }
  pp2sampling::Config bad_top_k = seeded;
  bad_top_k.top_k = 4;
  error.clear();
  require(!pp2sampling::select(logits, bad_top_k, greedy_state, token, error),
          "top-k larger than vocabulary rejected");

  std::cout << "sampling CPU checks passed\n";
}
