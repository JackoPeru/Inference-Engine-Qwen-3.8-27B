#include "hermes/weights.hpp"
#include <limits>
#include <utility>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <filesystem>
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace hermes {
namespace {
void swap_gguf(GgufFile& a, GgufFile& b) noexcept {
  using std::swap;
  swap(a.header, b.header);
  a.kv_str.swap(b.kv_str);
  a.kv_u64.swap(b.kv_u64);
  a.kv_f64.swap(b.kv_f64);
  a.tensors.swap(b.tensors);
  a.tensor_index.swap(b.tensor_index);
  swap(a.data_offset, b.data_offset);
  swap(a.alignment, b.alignment);
  a.path.swap(b.path);
}
} // namespace

struct GgufWeightBackend::Mapping {
  const uint8_t* base = nullptr;
  uint64_t len = 0;
#ifdef _WIN32
  HANDLE file = INVALID_HANDLE_VALUE;
  HANDLE section = nullptr;
#else
  int fd = -1;
#endif

  Mapping() = default;
  Mapping(const Mapping&) = delete;
  Mapping& operator=(const Mapping&) = delete;

  ~Mapping() {
#ifdef _WIN32
    if (base) ::UnmapViewOfFile(base);
    if (section) ::CloseHandle(section);
    if (file != INVALID_HANDLE_VALUE) ::CloseHandle(file);
#else
    if (base) ::munmap(const_cast<uint8_t*>(base), static_cast<size_t>(len));
    if (fd >= 0) ::close(fd);
#endif
  }

  void open(const std::string& path) {
#ifdef _WIN32
    const std::wstring wide_path = std::filesystem::path(path).wstring();
    file = ::CreateFileW(wide_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) throw GgufError("mmap open failed: " + path);

    LARGE_INTEGER size{};
    if (!::GetFileSizeEx(file, &size) || size.QuadPart <= 0)
      throw GgufError("mmap file size failed: " + path);
    len = static_cast<uint64_t>(size.QuadPart);
    if (len > std::numeric_limits<size_t>::max())
      throw GgufError("GGUF too large to map in this process: " + path);

    section = ::CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!section) throw GgufError("CreateFileMappingW failed: " + path);
    base = static_cast<const uint8_t*>(::MapViewOfFile(section, FILE_MAP_READ, 0, 0, 0));
    if (!base) throw GgufError("MapViewOfFile failed: " + path);
#else
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw GgufError("mmap open failed: " + path);

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0)
      throw GgufError("mmap fstat failed: " + path);
    if (static_cast<uint64_t>(st.st_size) > std::numeric_limits<size_t>::max())
      throw GgufError("GGUF too large to map in this process: " + path);
    len = static_cast<uint64_t>(st.st_size);

    void* mapped = ::mmap(nullptr, static_cast<size_t>(len), PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) throw GgufError("mmap failed: " + path);
    base = static_cast<const uint8_t*>(mapped);
#endif
  }
};

GgufWeightBackend::GgufWeightBackend() = default;
GgufWeightBackend::~GgufWeightBackend() = default;

void GgufWeightBackend::open(const std::string& path) {
  GgufFile next_file;
  next_file.open(path, true);

  auto next_mapping = std::make_unique<Mapping>();
  next_mapping->open(path);
  next_file.validate_or_throw(next_mapping->len);

  // Both swaps are non-throwing: failed opens keep the prior file and view intact.
  swap_gguf(gf_, next_file);
  mapping_.swap(next_mapping);
}

ITensorView GgufWeightBackend::view(const std::string& name) {
  const auto& ti = gf_.find(name);
  if (!mapping_ || !mapping_->base) throw GgufError("GGUF data is not mapped");
  if (gf_.data_offset > mapping_->len)
    throw GgufError("GGUF data offset exceeds mapped file");
  const uint64_t remaining = mapping_->len - gf_.data_offset;
  if (ti.offset > remaining || ti.n_bytes > remaining - ti.offset)
    throw GgufError("tensor exceeds mapped file: " + ti.name);
  const uint64_t offset = gf_.data_offset + ti.offset;
  if (offset > std::numeric_limits<size_t>::max())
    throw GgufError("tensor offset exceeds process address space: " + ti.name);
  return {&ti, mapping_->base + static_cast<size_t>(offset), ti.n_bytes};
}
} // namespace hermes
