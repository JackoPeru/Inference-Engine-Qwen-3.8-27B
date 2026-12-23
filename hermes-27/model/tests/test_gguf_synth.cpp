// Synthetic tests: NVFP4 math, strict GGUF parsing, and mmap backend ownership.
#include "hermes/gguf.hpp"
#include "hermes/weights.hpp"
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <type_traits>
#include <vector>
#include <bit>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#else
#include <unistd.h>
#endif

using namespace hermes;
namespace fs = std::filesystem;
static_assert(!std::is_copy_constructible_v<GgufWeightBackend>);
static_assert(!std::is_copy_assignable_v<GgufWeightBackend>);
static_assert(!std::is_move_constructible_v<GgufWeightBackend>);
static_assert(!std::is_move_assignable_v<GgufWeightBackend>);
#ifdef _WIN32
constexpr size_t mapping_resources = 2;
#else
constexpr size_t mapping_resources = 1;
#endif

namespace {
template<class T> void append(std::vector<uint8_t>& out, T value) {
  const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
  out.insert(out.end(), bytes, bytes + sizeof(value));
}

void append_string(std::vector<uint8_t>& out, const std::string& value) {
  append<uint64_t>(out, value.size());
  out.insert(out.end(), value.begin(), value.end());
}

struct TensorSpec {
  std::string name;
  uint64_t dim;
  uint32_t type;
  uint64_t offset;
};

void write_strict_fixture(const fs::path& path) {
  static_assert(std::endian::native == std::endian::little);
  const char* required[] = {
      "token_embd.weight", "output.weight", "output_norm.weight",
      "blk.0.attn_qkv.weight", "blk.3.attn_q.weight",
      "blk.64.nextn.eh_proj.weight"};
  std::vector<TensorSpec> tensors;
  tensors.reserve(800);
  uint64_t data_end = 0;
  for (uint32_t i = 0; i < 800; ++i) {
    const bool nvfp4 = i == 0;
    const uint64_t size = nvfp4 ? 36 : 4;
    data_end = (data_end + 31) & ~uint64_t{31};
    const std::string name = i < 6 ? required[i] : "synthetic.tensor." + std::to_string(i);
    tensors.push_back({name, nvfp4 ? 64u : 1u, nvfp4 ? 40u : 0u, data_end});
    data_end += size;
  }

  std::vector<uint8_t> bytes;
  append<uint32_t>(bytes, 0x46554747);
  append<uint32_t>(bytes, 3);
  append<uint64_t>(bytes, tensors.size());
  append<uint64_t>(bytes, 1);
  append_string(bytes, "general.architecture");
  append<uint32_t>(bytes, 8); // GGUF string KV
  append_string(bytes, "qwen3_5");
  for (const auto& tensor : tensors) {
    append_string(bytes, tensor.name);
    append<uint32_t>(bytes, 1);
    append<uint64_t>(bytes, tensor.dim);
    append<uint32_t>(bytes, tensor.type);
    append<uint64_t>(bytes, tensor.offset);
  }

  const uint64_t data_offset = (bytes.size() + 31) & ~uint64_t{31};
  bytes.resize(static_cast<size_t>(data_offset + data_end), 0);
  bytes[data_offset + tensors[0].offset] = 0xD1;
  bytes[data_offset + tensors[0].offset + 35] = 0x6E;
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  assert(file);
  file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  assert(file.good());
}

void write_bad_fixture(const fs::path& path) {
  std::vector<uint8_t> bytes;
  append<uint32_t>(bytes, 0x46554747);
  append<uint32_t>(bytes, 3);
  append<uint64_t>(bytes, 0);
  append<uint64_t>(bytes, 0);
  bytes.resize(32, 0);
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  assert(file);
  file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  assert(file.good());
}

void write_bad_magic_fixture(const fs::path& path) {
  const uint32_t bad_magic = 0;
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  assert(file);
  file.write(reinterpret_cast<const char*>(&bad_magic), sizeof(bad_magic));
  assert(file.good());
}

void check_tensor_bounds(const fs::path& path) {
  struct Case {
    std::vector<uint64_t> dimensions;
    const char* error;
  };
  const Case cases[] = {
      {{1ULL << 62}, "GGUF row byte size overflow"},
      {{1ULL << 32, 1ULL << 32}, "GGUF tensor element count overflow"},
      {{1ULL << 32, 1ULL << 30}, "GGUF tensor byte size overflow"},
  };
  for (const auto& test : cases) {
    std::vector<uint8_t> bytes;
    append<uint32_t>(bytes, 0x46554747);
    append<uint32_t>(bytes, 3);
    append<uint64_t>(bytes, 1);
    append<uint64_t>(bytes, 0);
    append_string(bytes, "tensor");
    append<uint32_t>(bytes, static_cast<uint32_t>(test.dimensions.size()));
    for (auto dimension : test.dimensions) append<uint64_t>(bytes, dimension);
    append<uint32_t>(bytes, static_cast<uint32_t>(GgmlType::F32));
    append<uint64_t>(bytes, 0);
    bytes.resize(((bytes.size() + 31) & ~size_t{31}) + sizeof(float), 0);
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    file.close();
    assert(file.good());

    bool rejected = false;
    try {
      GgufFile{}.open(path.string());
    } catch (const GgufError& error) {
      rejected = std::string(error.what()) == test.error;
    }
    assert(rejected);
  }
}

void check_truncated_string(const fs::path& path) {
  std::vector<uint8_t> bytes;
  append<uint32_t>(bytes, 0x46554747);
  append<uint32_t>(bytes, 3);
  append<uint64_t>(bytes, 0);
  append<uint64_t>(bytes, 1);
  append<uint64_t>(bytes, 4);
  bytes.push_back('a');
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  file.write(reinterpret_cast<const char*>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
  file.close();
  assert(file.good());

  bool truncated = false;
  try {
    GgufFile{}.open(path.string());
  } catch (const GgufError& error) {
    truncated = std::string(error.what()) == "GGUF truncated";
  }
  assert(truncated);
}

size_t open_resource_count() {
#ifdef _WIN32
  DWORD count = 0;
  const BOOL ok = GetProcessHandleCount(GetCurrentProcess(), &count);
  assert(ok);
  (void)ok;
  return count;
#else
  size_t count = 0;
  for (const auto& entry : fs::directory_iterator("/proc/self/fd")) {
    (void)entry;
    ++count;
  }
  return count;
#endif
}

void assert_fixture_view(GgufWeightBackend& backend) {
  const auto tensor = backend.view("token_embd.weight");
  assert(tensor.info != nullptr);
  assert(tensor.data != nullptr);
  assert(tensor.size == 36);
  assert(tensor.info->type == GgmlType::NVFP4);
  assert(tensor.data[0] == 0xD1);
  assert(tensor.data[35] == 0x6E);
}
} // namespace

int main() {
  assert(std::fabs(e2m1_to_fp32(0) - 0.0f) < 1e-6);
  assert(std::fabs(e2m1_to_fp32(1) - 0.5f) < 1e-6);
  assert(std::fabs(e2m1_to_fp32(6) - 4.0f) < 1e-6);
  assert(std::fabs(e2m1_to_fp32(7) - 6.0f) < 1e-6);
  assert(std::fabs(e2m1_to_fp32(14) + 4.0f) < 1e-6);
  assert(ue4m3_to_fp32(0) == 0.0f);
  assert(ue4m3_to_fp32(0x7F) == 0.0f);
  assert(std::fabs(ue4m3_to_fp32(0x40) - 1.0f) < 1e-6);
  assert(ggml_row_size(GgmlType::NVFP4, 64) == 36);
  assert(ggml_row_size(GgmlType::NVFP4, 5120) == 5120 / 64 * 36);
  assert(ggml_row_size(GgmlType::BF16, 5120) == 5120 * 2);
  uint8_t block[36] = {};
  block[0] = block[1] = block[2] = block[3] = 0x40;
  for (int i = 4; i < 36; ++i) block[i] = 0x11;
  float output[64];
  nvfp4_block_dequant(block, output);
  for (float value : output) assert(std::fabs(value - 1.0f) < 1e-5);

  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
#ifdef _WIN32
  const auto pid = _getpid();
#else
  const auto pid = getpid();
#endif
  const std::string stem = "hermes_gguf_weights_" + std::to_string(pid) + "_" + std::to_string(stamp);
  const fs::path good = fs::temp_directory_path() / (stem + ".gguf");
  const fs::path bad = fs::temp_directory_path() / (stem + ".bad.gguf");
  const fs::path bad_magic = fs::temp_directory_path() / (stem + ".magic.bad.gguf");
  const fs::path bad_bounds = fs::temp_directory_path() / (stem + ".bounds.bad.gguf");
  write_strict_fixture(good);
  write_bad_fixture(bad);
  write_bad_magic_fixture(bad_magic);

  GgufFile parser;
  bool magic_rejected = false;
  try { parser.open(bad_magic.string(), true); } catch (const GgufError&) { magic_rejected = true; }
  assert(magic_rejected);
  check_tensor_bounds(bad_bounds);
  check_truncated_string(bad_bounds);

  const size_t resources_before = open_resource_count();
  {
    GgufWeightBackend backend;
    backend.open(good.string());
    assert_fixture_view(backend);
    assert(open_resource_count() == resources_before + mapping_resources);

    const auto old_view = backend.view("token_embd.weight");
    const std::string old_path = backend.file().path;
    bool rejected = false;
    try { backend.open(bad.string()); } catch (const GgufError&) { rejected = true; }
    assert(rejected);
    assert(backend.file().path == old_path);
    const auto retained = backend.view("token_embd.weight");
    assert(retained.info == old_view.info);
    assert(retained.data == old_view.data);
    assert_fixture_view(backend);

    for (int i = 0; i < 8; ++i) {
      backend.open(good.string());
      assert_fixture_view(backend);
      assert(open_resource_count() == resources_before + mapping_resources);
      if (i == 3) {
        rejected = false;
        try { backend.open(bad.string()); } catch (const GgufError&) { rejected = true; }
        assert(rejected);
        assert(backend.file().path == good.string());
        assert_fixture_view(backend);
        assert(open_resource_count() == resources_before + mapping_resources);
      }
    }
  }
  assert(open_resource_count() == resources_before);

  std::error_code ignored;
  fs::remove(good, ignored);
  fs::remove(bad, ignored);
  fs::remove(bad_magic, ignored);
  fs::remove(bad_bounds, ignored);
  std::puts("SYNTH OK: NVFP4, strict GGUF, transactional mmap reopen and cleanup pass");
  return 0;
}
