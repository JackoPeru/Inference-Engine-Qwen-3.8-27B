#include "pp2_fwd.hpp"
#include "../distributed/sampling.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fcntl.h>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <sys/stat.h>

#ifdef _WIN32
#include <io.h>
#define dup _dup
#define dup2 _dup2
#define close _close
#define fileno _fileno
#define fdopen _fdopen
#else
#include <unistd.h>
#endif

namespace {
constexpr int kVocab = 248320;
constexpr int kMaxContext = pp2::DecodeState::MAX_CONTEXT;
constexpr std::size_t kPrefillMax = 64; // PIN_TMAX in pp2_fwd.cu

struct Options {
  std::string model;
  std::vector<std::vector<int>> prompts;
  int max_new_tokens = 4;
  int eos_token = -1;
  pp2sampling::Config sampling;
  bool verify_prefill = false;
  bool batched_prefill = false;
  bool sliding_kv = false;
  std::string logits_dump_dir;
};

void usage(FILE* out) {
  std::fprintf(out,
    "Usage: hermes_generate --model FILE.gguf --prompt-ids ID[,ID...] "
    "[--prompt-ids ID[,ID...]] [--max-new-tokens N] [--eos-token ID] "
    "[--temperature T] [--top-k K] [--top-p P] [--seed N] "
    "[--verify-prefill] [--batched-prefill] [--sliding-kv] "
    "[--dump-logits-dir EXISTING_DIRECTORY]\n"
    "Target-only PP2 token-ID generation; greedy by default, MTP off.\n"
    "Sampling: temperature 0..2, top-k 0..248320, top-p (0,1], seed >=0.\n"
    "EOS defaults to GGUF metadata.\n"
    "Each prompt gets fresh decode state. Context limit: 8192 tokens.\n"
    "Default seed runs decode_step per token (sequential T=1).\n"
    "--batched-prefill seeds the persistent decode state with one T<=64 PP2 prefill;\n"
    "default GEMV uses raw GGUF; HERMES_PP2_PREFILL_BF16=1 remains a strict\n"
    "experimental quality gate and can reject the request.\n"
    "--verify-prefill compares seed logits with full prefill (prompt <= 64).\n"
    "--sliding-kv requires HERMES_PP2_SLIDING_KV=1 and uses exactly 8192\n"
    "resident KV slots; prompt <=8192, max-new-tokens 1..8192. Positions\n"
    "remain absolute (<2^20), but full attention evicts older KV entries.\n"
    "Sliding requires sequential decode and refuses batched/verify prefill,\n"
    "BF16 prefill, packed4 GEMV and L26 debug modes. Experimental only.\n"
    "Chunked prefill and MTP are not supported by this path.\n"
    "Optional logits dump creates prompt_<index>_step_<index>.f32 files;\n"
    "step 0 is post-seed logits for the first generated target token.\n");
}

bool dump_logits(const std::string& dir, std::size_t prompt_index, int step,
                 const std::vector<float>& logits, std::string& err) {
  if(logits.size() != (std::size_t)kVocab) {
    err = "logits dump: unexpected logit count";
    return false;
  }
  const std::string final_path =
      dir + "/prompt_" + std::to_string(prompt_index) +
      "_step_" + std::to_string(step) + ".f32";
  const std::string partial = final_path + ".partial";
  // Exclusive private creation: a pre-existing partial/symlink must never
  // be truncated. These optional dumps may contain private model activations.
#ifdef _WIN32
  const int fd = _open(partial.c_str(), _O_BINARY | _O_WRONLY | _O_CREAT |
                      _O_EXCL, _S_IREAD | _S_IWRITE);
#else
  const int fd = ::open(partial.c_str(),
                        O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW,
                        S_IRUSR | S_IWUSR);
#endif
  if(fd < 0) {
    err = "logits dump: partial exists or cannot be exclusively created";
    return false;
  }
  FILE* out = fdopen(fd, "wb");
  if(!out) {
    close(fd);
    std::remove(partial.c_str());
    err = "logits dump: cannot open private partial";
    return false;
  }
  const std::size_t written = std::fwrite(logits.data(), sizeof(float), logits.size(), out);
  const bool closed = std::fclose(out) == 0;
  if(written != logits.size() || !closed) {
    std::remove(partial.c_str());
    err = "logits dump: short write or close error at " + partial;
    return false;
  }
  // A hard-link within the SAME directory atomically creates the final name
  // only when it does not exist. rename(2) would overwrite existing evidence
  // on Linux, including a previously validated capture or final symlink.
  std::error_code publish_error;
  std::filesystem::create_hard_link(partial, final_path, publish_error);
  if(publish_error) {
    std::remove(partial.c_str());
    err = "logits dump: target exists or atomic no-replace publish failed";
    return false;
  }
  std::error_code cleanup_error;
  std::filesystem::remove(partial, cleanup_error);
  if(cleanup_error) {
    err = "logits dump: private partial cleanup failed after publish";
    return false;
  }
  return true;
}

bool parse_int(std::string_view s, int& value) {
  if(s.empty()) return false;
  auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), value);
  return ec == std::errc{} && end == s.data() + s.size();
}

bool parse_uint64(std::string_view s, std::uint64_t& value) {
  if(s.empty()) return false;
  auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), value);
  return ec == std::errc{} && end == s.data() + s.size();
}

bool parse_double(std::string_view s, double& value) {
  if(s.empty()) return false;
  auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), value,
                                  std::chars_format::general);
  return ec == std::errc{} && end == s.data() + s.size();
}

bool parse_ids(std::string_view text, std::vector<int>& ids) {
  if(text.empty()) return false;
  while(!text.empty()) {
    const std::size_t comma = text.find(',');
    std::string_view part = text.substr(0, comma);
    while(!part.empty() && part.front() == ' ') part.remove_prefix(1);
    while(!part.empty() && part.back() == ' ') part.remove_suffix(1);
    int id = -1;
    if(!parse_int(part, id) || id < 0 || id >= kVocab) return false;
    ids.push_back(id);
    if(comma == std::string_view::npos) break;
    text.remove_prefix(comma + 1);
    if(text.empty()) return false;
  }
  return !ids.empty();
}

bool parse_options(int argc, char** argv, Options& opts) {
  for(int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if(arg == "--help" || arg == "-h") { usage(stdout); return false; }
    if(arg == "--verify-prefill") { opts.verify_prefill = true; continue; }
    if(arg == "--batched-prefill") { opts.batched_prefill = true; continue; }
    if(arg == "--sliding-kv") { opts.sliding_kv = true; continue; }
    if(i + 1 >= argc) {
      std::fprintf(stderr, "ERROR: missing value for %.*s\n", (int)arg.size(), arg.data());
      return false;
    }
    const std::string_view value(argv[++i]);
    if(arg == "--model") opts.model.assign(value);
    else if(arg == "--dump-logits-dir") opts.logits_dump_dir.assign(value);
    else if(arg == "--prompt-ids") {
      std::vector<int> ids;
      if(!parse_ids(value, ids)) {
        std::fprintf(stderr, "ERROR: invalid token IDs: %.*s\n", (int)value.size(), value.data());
        return false;
      }
      opts.prompts.push_back(std::move(ids));
    } else if(arg == "--max-new-tokens") {
      if(!parse_int(value, opts.max_new_tokens) || opts.max_new_tokens < 1 || opts.max_new_tokens > kMaxContext) {
        std::fprintf(stderr, "ERROR: max-new-tokens must be 1..%d\n", kMaxContext);
        return false;
      }
    } else if(arg == "--eos-token") {
      if(!parse_int(value, opts.eos_token) || opts.eos_token < 0 || opts.eos_token >= kVocab) {
        std::fprintf(stderr, "ERROR: eos-token must be in 0..%d\n", kVocab - 1);
        return false;
      }
    } else if(arg == "--temperature") {
      if(!parse_double(value, opts.sampling.temperature) ||
         !std::isfinite(opts.sampling.temperature) ||
         opts.sampling.temperature < 0.0 || opts.sampling.temperature > 2.0) {
        std::fprintf(stderr, "ERROR: temperature must be finite and in 0..2\n");
        return false;
      }
    } else if(arg == "--top-k") {
      std::uint64_t top_k = 0;
      if(!parse_uint64(value, top_k) || top_k > kVocab) {
        std::fprintf(stderr, "ERROR: top-k must be in 0..%d\n", kVocab);
        return false;
      }
      opts.sampling.top_k = static_cast<std::size_t>(top_k);
    } else if(arg == "--top-p") {
      if(!parse_double(value, opts.sampling.top_p) ||
         !std::isfinite(opts.sampling.top_p) ||
         opts.sampling.top_p <= 0.0 || opts.sampling.top_p > 1.0) {
        std::fprintf(stderr, "ERROR: top-p must be finite and in (0,1]\n");
        return false;
      }
    } else if(arg == "--seed") {
      std::uint64_t seed = 0;
      if(!parse_uint64(value, seed)) {
        std::fprintf(stderr, "ERROR: seed must be a non-negative integer\n");
        return false;
      }
      opts.sampling.seed = seed;
    } else {
      std::fprintf(stderr, "ERROR: unknown option: %.*s\n", (int)arg.size(), arg.data());
      return false;
    }
  }
  if(opts.model.empty() || opts.prompts.empty()) {
    std::fprintf(stderr, "ERROR: --model and at least one --prompt-ids are required\n");
    usage(stderr);
    return false;
  }
  const char* sliding_env = std::getenv("HERMES_PP2_SLIDING_KV");
  const bool backend_sliding = sliding_env && std::string_view(sliding_env) == "1";
  if(opts.sliding_kv && !backend_sliding) {
    std::fprintf(stderr, "ERROR: --sliding-kv requires HERMES_PP2_SLIDING_KV=1\n");
    return false;
  }
  if(!opts.sliding_kv && backend_sliding) {
    std::fprintf(stderr, "ERROR: HERMES_PP2_SLIDING_KV=1 requires explicit --sliding-kv\n");
    return false;
  }
  if(opts.sliding_kv) {
    if(opts.verify_prefill || opts.batched_prefill) {
      std::fprintf(stderr, "ERROR: --sliding-kv cannot combine with --verify-prefill or --batched-prefill\n");
      return false;
    }
    const char* packed = std::getenv("HERMES_NVFP4_GEMV");
    const char* bf16 = std::getenv("HERMES_PP2_PREFILL_BF16");
    if((packed && std::string_view(packed) == "packed4") ||
       (bf16 && std::string_view(bf16) == "1") ||
       std::getenv("HERMES_L26")) {
      std::fprintf(stderr, "ERROR: --sliding-kv incompatible with packed4 GEMV, BF16 prefill or L26 debug\n");
      return false;
    }
  }
  if(!opts.logits_dump_dir.empty()) {
    std::error_code ec;
    const auto root = std::filesystem::path(opts.logits_dump_dir);
    const auto canonical_root = std::filesystem::canonical(root, ec);
    if(ec || canonical_root != root.lexically_normal() ||
       !std::filesystem::is_directory(root, ec) || ec) {
      std::fprintf(stderr, "ERROR: --dump-logits-dir requires a canonical existing directory (no symlink aliases)\n");
      return false;
    }
#ifndef _WIN32
    struct stat st{};
    if(::stat(opts.logits_dump_dir.c_str(), &st) != 0 ||
       !S_ISDIR(st.st_mode) || st.st_uid != geteuid() ||
       (st.st_mode & (S_IRWXG | S_IRWXO)) != 0) {
      std::fprintf(stderr, "ERROR: --dump-logits-dir must be owner-only (0700)\n");
      return false;
    }
#endif
  }
  for(std::size_t i = 0; i < opts.prompts.size(); ++i) {
    const auto size = opts.prompts[i].size();
    if(opts.sliding_kv && size > (std::size_t)kMaxContext) {
      std::fprintf(stderr, "ERROR: prompt %zu exceeds sliding seed context limit %d\n", i, kMaxContext);
      return false;
    }
    if(opts.sliding_kv &&
       size + (std::size_t)opts.max_new_tokens - 1 >
           (std::size_t)pp2::SLIDING_KV_ABSOLUTE_POSITION_LIMIT) {
      std::fprintf(stderr, "ERROR: prompt %zu plus generation exceeds sliding absolute position limit\n", i);
      return false;
    }
    if(!opts.sliding_kv &&
       (size > (std::size_t)kMaxContext ||
        size + (std::size_t)opts.max_new_tokens - 1 > (std::size_t)kMaxContext)) {
      std::fprintf(stderr, "ERROR: prompt %zu plus max-new-tokens needs more than PP2 context limit %d\n", i, kMaxContext);
      return false;
    }
    if(opts.verify_prefill && size > kPrefillMax) {
      std::fprintf(stderr, "ERROR: prompt %zu exceeds full-prefill limit %zu for --verify-prefill\n", i, kPrefillMax);
      return false;
    }
    if(opts.batched_prefill && size > kPrefillMax) {
      std::fprintf(stderr, "ERROR: prompt %zu exceeds batched state prefill limit %zu\n", i, kPrefillMax);
      return false;
    }
  }
  return true;
}

// PP2 currently prints diagnostics to stdout. Keep them on stderr; reserve the
// original stdout descriptor for one JSON object per generated prompt.
class SplitOutput {
 public:
  SplitOutput() {
    std::fflush(stdout);
    const int saved = dup(fileno(stdout));
    if(saved < 0) return;
    if(dup2(fileno(stderr), fileno(stdout)) < 0) { close(saved); return; }
    json_ = fdopen(saved, "w");
    if(!json_) close(saved);
  }
  ~SplitOutput() { if(json_) std::fclose(json_); }
  FILE* json() const { return json_; }
 private:
  FILE* json_ = nullptr;
};

bool argmax(const std::vector<float>& logits, int& token, std::string& err) {
  if(logits.size() != (std::size_t)kVocab) { err = "unexpected logits size"; return false; }
  float best = -std::numeric_limits<float>::infinity();
  token = -1;
  for(int i = 0; i < kVocab; ++i) {
    const float value = logits[(std::size_t)i];
    if(!std::isfinite(value)) { err = "non-finite logit at token " + std::to_string(i); return false; }
    if(value > best) { best = value; token = i; }
  }
  return token >= 0;
}

void print_ids(FILE* out, const std::vector<int>& ids) {
  std::fputc('[', out);
  for(std::size_t i = 0; i < ids.size(); ++i)
    std::fprintf(out, "%s%d", i ? "," : "", ids[i]);
  std::fputc(']', out);
}
} // namespace

int main(int argc, char** argv) {
  Options opts;
  if(!parse_options(argc, argv, opts)) {
    for(int i = 1; i < argc; ++i)
      if(std::string_view(argv[i]) == "--help" || std::string_view(argv[i]) == "-h") return 0;
    return 2;
  }

  SplitOutput output;
  FILE* json = output.json();
  if(!json) { std::fprintf(stderr, "ERROR: cannot separate JSON stdout from PP2 diagnostics\n"); return 1; }

  pp2::Stats stats;
  std::string err;
  if(!pp2::upload(stats, err, opts.model)) {
    std::fprintf(stderr, "ERROR: PP2 upload failed: %s\n", err.c_str());
    pp2::free_all();
    return 1;
  }
  const int eos = opts.eos_token >= 0 ? opts.eos_token : pp2::eos_token_id();
  if(eos < 0) {
    std::fprintf(stderr, "ERROR: GGUF lacks valid tokenizer.ggml.eos_token_id; pass --eos-token\n");
    pp2::free_all();
    return 1;
  }
  std::fprintf(stderr, "MODEL %s eos=%d context_limit=%d MTP=off\n", opts.model.c_str(), eos, kMaxContext);
  if(opts.sliding_kv)
    std::fprintf(stderr, "SLIDING KV window=%d absolute_position_limit=%d experimental=1\n",
                 kMaxContext, pp2::SLIDING_KV_ABSOLUTE_POSITION_LIMIT);

  for(std::size_t pi = 0; pi < opts.prompts.size(); ++pi) {
    const auto& prompt = opts.prompts[pi];
    std::vector<float> reference;
    if(opts.verify_prefill) {
      auto full = pp2::prefill(prompt, stats, err);
      if(full.empty()) {
        std::fprintf(stderr, "ERROR: prompt %zu full prefill failed: %s\n", pi, err.c_str());
        pp2::free_all();
        return 1;
      }
      const std::size_t expected = prompt.size() * (std::size_t)kVocab;
      if(full.size() != expected) {
        // Never form iterators into a truncated backend result: a nonempty
        // vector can still be shorter than the requested T*VOC logits.
        std::fprintf(stderr,
          "ERROR: prompt %zu unexpected full-prefill logits count: got %zu expected %zu\n",
          pi, full.size(), expected);
        pp2::free_all();
        return 1;
      }
      const std::size_t offset = (prompt.size() - 1) * (std::size_t)kVocab;
      reference.assign(full.begin() + offset, full.begin() + offset + kVocab);
    }

    pp2::DecodeState state{};
    const int context_capacity=opts.sliding_kv ? kMaxContext :
        (int)(prompt.size()+(std::size_t)opts.max_new_tokens-1);
    if(!pp2::decode_init(state, err, context_capacity)) {
      std::fprintf(stderr, "ERROR: prompt %zu decode init failed: %s\n", pi, err.c_str());
      pp2::free_all();
      return 1;
    }
    std::fprintf(stderr, "SEED prompt=%zu mode=%s capacity=%d\n",
                 pi, opts.batched_prefill ? "batched-raw-gguf" : "token-by-token", context_capacity);
    std::vector<float> logits;
    const auto seed_started = std::chrono::steady_clock::now();
    if(opts.batched_prefill) {
      pp2::Stats prefill_stats;
      auto all = pp2::prefill_into_decode_state(prompt, state, prefill_stats, err);
      if(all.size() != prompt.size() * (std::size_t)kVocab) {
        std::fprintf(stderr, "ERROR: prompt %zu batched seeded prefill failed: %s\n", pi, err.c_str());
        pp2::decode_free(state);
        pp2::free_all();
        return 1;
      }
      logits.assign(all.end() - kVocab, all.end());
    } else {
      for(std::size_t pos = 0; pos < prompt.size(); ++pos) {
        logits = pp2::decode_step(prompt[pos], state, (long)pos, err);
        if(logits.empty()) {
          std::fprintf(stderr, "ERROR: prompt %zu token-by-token seed failed at pos %zu: %s\n", pi, pos, err.c_str());
          pp2::decode_free(state);
          pp2::free_all();
          return 1;
        }
      }
    }
    const auto seed_ended = std::chrono::steady_clock::now();

    if(opts.verify_prefill) {
      int decode_top = -1, prefill_top = -1;
      if(!argmax(logits, decode_top, err) || !argmax(reference, prefill_top, err)) {
        std::fprintf(stderr, "ERROR: prompt %zu prefill compare failed: %s\n", pi, err.c_str());
        pp2::decode_free(state);
        pp2::free_all();
        return 1;
      }
      double max_abs = 0.0, mean_abs = 0.0;
      for(int i = 0; i < kVocab; ++i) {
        const double delta = std::abs((double)logits[(std::size_t)i] - reference[(std::size_t)i]);
        max_abs = std::max(max_abs, delta);
        mean_abs += delta;
      }
      mean_abs /= kVocab;
      std::fprintf(stderr, "VERIFY prompt=%zu full_prefill max_abs=%.6g mean_abs=%.6g argmax=%d/%d %s\n",
        pi, max_abs, mean_abs, decode_top, prefill_top,
        max_abs <= 2e-3 && decode_top == prefill_top ? "PASS" : "FAIL");
      if(max_abs > 2e-3 || decode_top != prefill_top) {
        pp2::decode_free(state);
        pp2::free_all();
        return 2;
      }
    }

    std::vector<int> generated;
    generated.reserve((std::size_t)opts.max_new_tokens);
    pp2sampling::State sampling_state;
    std::string stop_reason = "length";
    const auto generation_started = std::chrono::steady_clock::now();
    for(int step = 0; step < opts.max_new_tokens; ++step) {
      int next = -1;
      bool selected = false;
      if(logits.size() != (std::size_t)kVocab) {
        err = "unexpected logits size";
      } else {
        selected = pp2sampling::select(logits, opts.sampling, sampling_state,
                                       next, err);
      }
      if(!selected) {
        std::fprintf(stderr, "ERROR: prompt %zu token selection failed: %s\n", pi, err.c_str());
        pp2::decode_free(state);
        pp2::free_all();
        return 1;
      }
      if(!opts.logits_dump_dir.empty() &&
         !dump_logits(opts.logits_dump_dir, pi, step, logits, err)) {
        std::fprintf(stderr, "ERROR: prompt %zu logit dump step %d: %s\n", pi, step, err.c_str());
        pp2::decode_free(state);
        pp2::free_all();
        return 1;
      }
      generated.push_back(next);
      if(next == eos) { stop_reason = "eos"; break; }
      if(step + 1 == opts.max_new_tokens) break;
      const long pos = (long)prompt.size() + step;
      logits = pp2::decode_step(next, state, pos, err);
      if(logits.empty()) {
        std::fprintf(stderr, "ERROR: prompt %zu decode failed at pos %ld: %s\n", pi, pos, err.c_str());
        pp2::decode_free(state);
        pp2::free_all();
        return 1;
      }
    }
    const auto generation_ended = std::chrono::steady_clock::now();
    const double seed_ms = std::chrono::duration<double,std::milli>(seed_ended-seed_started).count();
    const double generation_ms = std::chrono::duration<double,std::milli>(generation_ended-generation_started).count();
    const std::size_t decode_steps = generated.empty() ? 0 : generated.size()-1;
    std::fprintf(stderr,
      "TIMING prompt=%zu seed_tokens=%zu seed_ms=%.3f decode_steps=%zu generation_ms=%.3f decode_steps_per_s=%.5f\n",
      pi,prompt.size(),seed_ms,decode_steps,generation_ms,
      generation_ms>0.0 ? (1000.0*decode_steps/generation_ms) : 0.0);
    pp2::decode_free(state);

    std::fprintf(json, "{\"prompt_index\":%zu,\"prompt_ids\":", pi);
    print_ids(json, prompt);
    std::fputs(",\"generated_token_ids\":", json);
    print_ids(json, generated);
    std::fprintf(json, ",\"stop_reason\":\"%s\"}\n", stop_reason.c_str());
    std::fflush(json);
    std::fprintf(stderr, "GEN prompt=%zu tokens=%zu stop=%s ids=", pi, generated.size(), stop_reason.c_str());
    for(std::size_t i = 0; i < generated.size(); ++i)
      std::fprintf(stderr, "%s%d", i ? "," : "", generated[i]);
    std::fputc('\n', stderr);
  }

  pp2::free_all();
  return 0;
}
