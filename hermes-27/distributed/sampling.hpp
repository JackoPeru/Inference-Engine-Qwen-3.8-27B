#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace pp2sampling {

inline constexpr std::size_t kTargetVocabSize = 248320;

struct Config {
  double temperature = 0.0;
  double top_p = 1.0;
  std::size_t top_k = 0;
  std::optional<std::uint64_t> seed;
};

struct State {
  std::optional<std::mt19937_64> rng;
};

inline bool validate(const Config& config, std::size_t vocab_size,
                     std::string& error) {
  if (!std::isfinite(config.temperature) || config.temperature < 0.0 ||
      config.temperature > 2.0) {
    error = "temperature must be finite and in 0..2";
    return false;
  }
  if (!std::isfinite(config.top_p) || config.top_p <= 0.0 ||
      config.top_p > 1.0) {
    error = "top_p must be finite and in (0,1]";
    return false;
  }
  if (vocab_size == 0 || vocab_size > kTargetVocabSize ||
      config.top_k > kTargetVocabSize || config.top_k > vocab_size) {
    error = "top_k must be 0..vocabulary size";
    return false;
  }
  return true;
}

inline double weight(float logit, float maximum, double temperature) {
  return std::exp((static_cast<double>(logit) - maximum) / temperature);
}

inline bool select(std::span<const float> logits, const Config& config,
                   State& state, int& token, std::string& error) {
  token = -1;
  error.clear();
  if (!validate(config, logits.size(), error)) return false;
  if (logits.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    error = "logits size exceeds token ID range";
    return false;
  }

  float maximum = -std::numeric_limits<float>::infinity();
  int greedy = -1;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    if (!std::isfinite(logits[i])) {
      error = "non-finite logit at token " + std::to_string(i);
      return false;
    }
    if (logits[i] > maximum) {
      maximum = logits[i];
      greedy = static_cast<int>(i);
    }
  }
  if (config.temperature == 0.0) {
    token = greedy;
    return true;
  }

  const auto draw = [&](double total, const auto& ids, std::size_t count) {
    const double unit = static_cast<double>((*state.rng)() >> 11) * 0x1.0p-53;
    const double target = unit * total;
    double cumulative = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
      const std::size_t id = ids(i);
      cumulative += weight(logits[id], maximum, config.temperature);
      if (target < cumulative) {
        token = static_cast<int>(id);
        return;
      }
    }
    token = static_cast<int>(ids(count - 1));
  };

  try {
    if (!state.rng) {
      std::uint64_t seed = 0;
      if (config.seed) {
        seed = *config.seed;
      } else {
        std::random_device random;
        seed = (static_cast<std::uint64_t>(random()) << 32) ^ random();
      }
      state.rng.emplace(seed);
    }

    if (config.top_k == 0 && config.top_p == 1.0) {
      double total = 0.0;
      for (float logit : logits) total += weight(logit, maximum, config.temperature);
      draw(total, [](std::size_t i) { return i; }, logits.size());
      return true;
    }

    std::vector<std::size_t> ids(logits.size());
    std::iota(ids.begin(), ids.end(), std::size_t{0});
    const auto by_logit = [&](std::size_t a, std::size_t b) {
      if (logits[a] != logits[b]) return logits[a] > logits[b];
      return a < b;
    };
    if (config.top_k > 0 && config.top_k < ids.size()) {
      const auto end = ids.begin() + static_cast<std::ptrdiff_t>(config.top_k);
      std::partial_sort(ids.begin(), end, ids.end(), by_logit);
      ids.resize(config.top_k);
    } else {
      std::sort(ids.begin(), ids.end(), by_logit);
    }

    double total = 0.0;
    for (const std::size_t id : ids)
      total += weight(logits[id], maximum, config.temperature);
    std::size_t count = ids.size();
    if (config.top_p < 1.0) {
      const double threshold = total * config.top_p;
      double cumulative = 0.0;
      for (std::size_t i = 0; i < ids.size(); ++i) {
        cumulative += weight(logits[ids[i]], maximum, config.temperature);
        if (cumulative >= threshold) {
          count = i + 1;
          break;
        }
      }
    }
    double filtered_total = 0.0;
    for (std::size_t i = 0; i < count; ++i)
      filtered_total += weight(logits[ids[i]], maximum, config.temperature);
    draw(filtered_total, [&](std::size_t i) { return ids[i]; }, count);
    return true;
  } catch (const std::exception&) {
    token = -1;
    error = "sampling initialization or allocation failed";
    return false;
  } catch (...) {
    token = -1;
    error = "sampling initialization or allocation failed";
    return false;
  }
}

}  // namespace pp2sampling
