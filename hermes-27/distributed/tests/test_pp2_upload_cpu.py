#!/usr/bin/env python3
"""CPU-only fake-CUDA regression for exact PP2 upload/free_all bodies."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = ROOT / "distributed/pp2_fwd.cu"


def extract_function(source: str, marker: str) -> str:
    if source.count(marker) != 1:
        raise AssertionError(f"missing/nonunique source marker: {marker}")
    start = source.index(marker)
    opening = source.find("{", start)
    if opening < 0:
        raise AssertionError("missing function body")
    depth = 0
    for i in range(opening, len(source)):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                return source[start:i + 1]
    raise AssertionError("unbalanced function body")


def find_compiler() -> tuple[str, Path | None] | None:
    configured = os.environ.get("CXX")
    if configured and shutil.which(configured):
        return configured, None
    if os.name == "nt":
        for year in ("2022", "2026"):
            for edition in ("Community", "Professional", "Enterprise", "BuildTools"):
                vcvars = Path(
                    f"C:/Program Files/Microsoft Visual Studio/{year}/"
                    f"{edition}/VC/Auxiliary/Build/vcvars64.bat"
                )
                if vcvars.exists():
                    return "cl.exe", vcvars
        return None
    for compiler in ("g++", "clang++"):
        if shutil.which(compiler):
            return compiler, None
    return None


HARNESS = r'''
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using std::size_t;
using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorUnknown = 1;
constexpr int cudaHostAllocDefault = 0;
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
const char* cudaGetErrorString(cudaError_t e) {
  return e == cudaSuccess ? "success" : "fake CUDA failure";
}

struct Allocation { int device; size_t bytes; };
std::unordered_map<void*, Allocation> device_allocations;
std::set<void*> pinned_allocations;
int current_device = 0;
int h2d_calls = 0, d2h_calls = 0;
int fail_h2d_at = 0, fail_d2h_at = 0;
int view_calls = 0, fail_view_at = 0;
bool fail_pinned = false;

cudaError_t cudaSetDevice(int device) {
  current_device = device;
  return cudaSuccess;
}
cudaError_t cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
  *total_bytes = 32ULL * 1024 * 1024 * 1024;
  size_t used = 0;
  for (const auto& entry : device_allocations)
    if (entry.second.device == current_device) used += entry.second.bytes;
  *free_bytes = *total_bytes - used;
  return cudaSuccess;
}
cudaError_t cudaMalloc(void** ptr, size_t bytes) {
  *ptr = std::malloc(bytes);
  if (!*ptr) return cudaErrorUnknown;
  device_allocations.emplace(*ptr, Allocation{current_device, bytes});
  return cudaSuccess;
}
cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes,
                       cudaMemcpyKind kind) {
  if (kind == cudaMemcpyHostToDevice && ++h2d_calls == fail_h2d_at)
    return cudaErrorUnknown;
  if (kind == cudaMemcpyDeviceToHost && ++d2h_calls == fail_d2h_at)
    return cudaErrorUnknown;
  std::memcpy(dst, src, bytes);
  return cudaSuccess;
}
cudaError_t cudaHostAlloc(void** ptr, size_t bytes, unsigned) {
  if (fail_pinned) { *ptr = nullptr; return cudaErrorUnknown; }
  *ptr = std::malloc(bytes);
  if (!*ptr) return cudaErrorUnknown;
  pinned_allocations.insert(*ptr);
  return cudaSuccess;
}
cudaError_t cudaFree(void* ptr) {
  if (!ptr) return cudaSuccess;
  auto it = device_allocations.find(ptr);
  if (it == device_allocations.end()) return cudaErrorUnknown;
  std::free(ptr);
  device_allocations.erase(it);
  return cudaSuccess;
}
cudaError_t cudaFreeHost(void* ptr) {
  if (!ptr) return cudaSuccess;
  auto it = pinned_allocations.find(ptr);
  if (it == pinned_allocations.end()) return cudaErrorUnknown;
  std::free(ptr);
  pinned_allocations.erase(it);
  return cudaSuccess;
}

struct Stats {
  size_t free0_before=0, free1_before=0, bytes_gpu0=0, bytes_gpu1=0;
  size_t free0_after=0, free1_after=0;
  double upload_sec=0, convert_ms_one=0;
};
struct WEntry {
  std::string name;
  int dev=-1;
  void* d=nullptr;
  size_t bytes=0;
  int ne0=0, ne1=0, gtype=-1;
};
struct Tensor {
  std::string name;
  std::vector<size_t> ne;
  int n_dims=1, type=0;
};
struct FakeFile { std::string path; std::vector<Tensor> tensors; };
struct WeightView { const void* data; size_t size; };
class GgufWeightBackend {
 public:
  GgufWeightBackend() {
    add("blk.0.attn_norm.weight");
    add("blk.0.extra.weight");
    add("output_norm.weight");
  }
  void open(const std::string& path) { file_.path = path; view_calls = 0; }
  const FakeFile& file() const { return file_; }
  WeightView view(const std::string& name) const {
    if (++view_calls == fail_view_at)
      throw std::runtime_error("fake GGUF view exception");
    const auto& values = data_.at(name);
    return {values.data(), values.size() * sizeof(float)};
  }
 private:
  void add(const std::string& name) {
    file_.tensors.push_back(Tensor{name, {2}, 1, 0});
    data_.emplace(name, std::vector<float>{1.0f, 2.0f});
  }
  FakeFile file_;
  std::map<std::string, std::vector<float>> data_;
};

constexpr int HID=4;
constexpr size_t PIN_TMAX=64;
static GgufWeightBackend g_be;
static bool g_up=false;
static std::unordered_map<std::string,WEntry> g_w0, g_w1;
static float* g_pinned=nullptr;
static Stats g_last_stats;
int dev_for(const std::string& name) {
  return name == "output_norm.weight" ? 1 : 0;
}
void free_all();
void verify(bool pass, const char* message) {
  if (!pass) {
    std::fprintf(stderr, "PP2_UPLOAD_CPU_FAIL %s\n", message);
    throw std::runtime_error(message);
  }
}
void verify_clean(const char* message) {
  verify(!g_up, message);
  verify(g_w0.empty() && g_w1.empty(), message);
  verify(device_allocations.empty(), message);
  verify(g_pinned == nullptr && pinned_allocations.empty(), message);
}
void reset_failures() {
  h2d_calls = d2h_calls = 0;
  fail_h2d_at = fail_d2h_at = 0;
  view_calls = fail_view_at = 0;
  fail_pinned = false;
}

'''


def make_harness(source: str) -> str:
    cuda_ok = next(
        (line for line in source.splitlines() if line.startswith("#define CUDA_OK(")),
        None,
    )
    if cuda_ok is None:
        raise AssertionError("production CUDA_OK macro missing")
    upload = extract_function(
        source, "bool upload(Stats& st, std::string& err, const std::string& model_path){"
    )
    free_all = extract_function(source, "void free_all(){")
    return HARNESS + cuda_ok + "\n" + upload + "\n" + free_all + r'''
int main() {
  Stats stats;
  std::string err;

  fail_h2d_at = 2;
  verify(!upload(stats, err, "fake.gguf"), "second H2D failure reported success");
  verify(!err.empty(), "H2D failure omitted error");
  verify_clean("H2D failure leaked upload resources");

  reset_failures();
  err.clear();
  verify(upload(stats, err, "fake.gguf"), "retry after H2D failure failed");
  verify(g_up && g_pinned && device_allocations.size() == 3 &&
         pinned_allocations.size() == 1, "successful retry did not own all resources");
  const size_t live_devices = device_allocations.size();
  Stats idempotent;
  verify(upload(idempotent, err, "fake.gguf"), "same-checkpoint idempotency failed");
  verify(device_allocations.size() == live_devices && pinned_allocations.size() == 1,
         "idempotent upload allocated duplicate resources");
  free_all();
  verify_clean("free_all did not release successful upload");

  fail_view_at = 2;
  err.clear();
  verify(!upload(stats, err, "fake.gguf"), "GGUF exception reported success");
  verify(!err.empty(), "GGUF exception omitted error");
  verify_clean("GGUF exception leaked upload resources");
  reset_failures();
  err.clear();
  verify(upload(stats, err, "fake.gguf"), "retry after GGUF exception failed");
  free_all();
  verify_clean("free_all did not release exception retry");

  fail_pinned = true;
  err.clear();
  verify(!upload(stats, err, "fake.gguf"), "pinned allocation failure reported success");
  verify(!err.empty(), "pinned allocation failure omitted error");
  verify_clean("pinned allocation failure leaked upload resources");
  reset_failures();
  err.clear();
  verify(upload(stats, err, "fake.gguf"), "retry after pinned failure failed");
  free_all();
  verify_clean("free_all did not release pinned-failure retry");

  reset_failures();
  fail_d2h_at = 1;
  err.clear();
  verify(!upload(stats, err, "fake.gguf"), "checksum D2H failure reported success");
  verify(!err.empty(), "checksum D2H failure omitted error");
  verify_clean("checksum D2H failure leaked upload resources");
  reset_failures();
  err.clear();
  verify(upload(stats, err, "fake.gguf"), "retry after checksum failure failed");
  free_all();
  verify_clean("final free_all did not release resources");
  std::puts("PP2_UPLOAD_CPU_PASS h2d pinned checksum retry idempotency");
}
'''


def compile_and_run(program: str) -> str:
    compiler = find_compiler()
    if compiler is None:
        raise unittest.SkipTest("No preinstalled C++ compiler; exact-body runtime mock skipped")
    name, vcvars = compiler
    with tempfile.TemporaryDirectory(prefix="h27_pp2_upload_cpu_") as temp_dir:
        temp = Path(temp_dir)
        source = temp / "upload_cpu.cpp"
        source.write_text(program, encoding="utf-8")
        executable = temp / ("upload_cpu.exe" if os.name == "nt" else "upload_cpu")
        if name == "cl.exe":
            import subprocess as sp
            build = temp / "build.cmd"
            build.write_text(
                "@echo off\n"
                f'call "{vcvars}" >nul || exit /b 91\n'
                f'cl.exe /nologo /std:c++20 /EHsc /W4 /WX /TP '
                f'"{source}" /Fe:"{executable}" || exit /b 92\n'
                f'"{executable}" || exit /b 93\n',
                encoding="ascii",
            )
            result = sp.run(
                ["cmd.exe", "/d", "/c", str(build)],
                cwd=temp, text=True, capture_output=True, timeout=120,
            )
        else:
            built = subprocess.run(
                [name, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                 "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                 str(source), "-o", str(executable)],
                cwd=temp, text=True, capture_output=True, timeout=120,
            )
            if built.returncode:
                raise AssertionError("fake-CUDA C++ compile failed:\n" +
                                     built.stdout + built.stderr)
            result = subprocess.run(
                [str(executable)], cwd=temp, text=True, capture_output=True,
                timeout=60,
            )
        if result.returncode:
            raise AssertionError(
                f"fake-CUDA runtime failed ({result.returncode}):\n"
                + result.stdout + result.stderr
            )
        return result.stdout


class PP2UploadCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = SOURCE_PATH.read_text(encoding="utf-8")

    def test_exact_upload_and_free_all_cpu_fake_cuda(self) -> None:
        output = compile_and_run(make_harness(self.source))
        self.assertIn("PP2_UPLOAD_CPU_PASS", output)


if __name__ == "__main__":
    unittest.main()
