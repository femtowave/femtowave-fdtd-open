#pragma once
// =============================================================================
// DeviceBuffer: ownership of GPU buffers, plus RAII wrappers for CUDA events and streams and a registry of the
// evolving state for snapshots.
//
// Every allocation is owned and freed. The operating system reclaims memory at process exit, so a single run
// would not show a leak, but when the solver is loaded as a library (e.g. from Python) repeated simulations in one
// process would otherwise accumulate device memory.
//
// Hard constraint: a DeviceBuffer must never be a kernel argument.
// nvcc does not apply __restrict__ optimisations to struct members; wrapping the pointer in a struct makes the
// H-field kernels 2.4-3.4 % slower. So DeviceBuffer only holds ownership on the host, and kernels receive .data()
// (a raw __restrict__ pointer) plus a Shape3. This is a measured constraint, not a style preference.
// =============================================================================

#include <cuda_runtime.h>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace fdtd {

// CUDA_CHECK is provided by the including solver (it throws, it does not exit). It is not redefined here; the
// includer must define it before including this header.
#ifndef CUDA_CHECK
#error "memory.hpp requires CUDA_CHECK to be defined first"
#endif

enum class MemKind { Device, Managed };

// ---------------------------------------------------------------------------
// Snapshots of the evolving state.
//
// Adjoint methods need "run to step K -> save -> continue -> return to step K and rerun", which requires that
// ALL evolving state can be enumerated in one place.
//
// A non-owning interface is used instead of moving every raw pointer into one struct, which would touch thousands
// of use sites and make kernel calls harder to read. The registry records only which buffers belong to the state;
// the pointer is queried at capture/restore time, so promote/demote replacing a pointer cannot make it stale.
// ---------------------------------------------------------------------------
class IBuffer {
public:
    virtual ~IBuffer() = default;
    virtual void*  raw_ptr() const = 0;
    virtual size_t bytes()   const = 0;
};

template <typename T>
class DeviceBuffer : public IBuffer {
public:
    DeviceBuffer() = default;

    // Allocate and zero-fill (same behaviour as dcalloc / xmalloc_managed).
    DeviceBuffer(size_t n, MemKind kind) : n_(n), kind_(kind) {
        if (n_ == 0) return;
        void* raw = nullptr;
        if (kind_ == MemKind::Device) {
            CUDA_CHECK(cudaMalloc(&raw, n_ * sizeof(T)));
        } else {
            CUDA_CHECK(cudaMallocManaged(&raw, n_ * sizeof(T)));
        }
        p_ = static_cast<T*>(raw);
        CUDA_CHECK(cudaMemset(p_, 0, n_ * sizeof(T)));
    }

    ~DeviceBuffer() { release(); }

    DeviceBuffer(const DeviceBuffer&)            = delete;   // unique ownership
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& o) noexcept
        : p_(o.p_), n_(o.n_), kind_(o.kind_) { o.p_ = nullptr; o.n_ = 0; }
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) {
            release();
            p_ = o.p_; n_ = o.n_; kind_ = o.kind_;
            o.p_ = nullptr; o.n_ = 0;
        }
        return *this;
    }

    void*  raw_ptr() const override { return static_cast<void*>(p_); }
    size_t bytes()   const override { return n_ * sizeof(T); }

    T*      data()  const { return p_; }
    size_t  size()  const { return n_; }
    MemKind kind()  const { return kind_; }
    explicit operator bool() const { return p_ != nullptr; }

    // managed -> device: allocate device memory, copy, free the managed buffer. data() changes afterwards.
    void promote_to_device() {
        if (!p_ || kind_ == MemKind::Device) return;
        void* raw = nullptr;
        CUDA_CHECK(cudaMalloc(&raw, n_ * sizeof(T)));
        CUDA_CHECK(cudaMemcpy(raw, p_, n_ * sizeof(T), cudaMemcpyDefault));
        CUDA_CHECK(cudaFree(p_));
        p_ = static_cast<T*>(raw);
        kind_ = MemKind::Device;
    }

    // device -> host: new[] + memcpy + cudaFree. Ownership passes to the returned unique_ptr; this buffer becomes
    // empty.
    std::unique_ptr<T[]> demote_to_host() {
        std::unique_ptr<T[]> h(new T[n_]);
        if (p_) {
            CUDA_CHECK(cudaMemcpy(h.get(), p_, n_ * sizeof(T), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaFree(p_));
            p_ = nullptr; n_ = 0;
        }
        return h;
    }

    void release() {
        if (p_) { (void)cudaFree(p_); p_ = nullptr; }   // no exceptions from a destructor
        n_ = 0;
    }

private:
    T*      p_    = nullptr;
    size_t  n_    = 0;
    MemKind kind_ = MemKind::Device;
};

// ---------------------------------------------------------------------------
// ScopedEvent: ownership of a cudaEvent.
//
// An event that is never destroyed leaks a handle; thousands of runs in one process would exhaust them.
// Converts implicitly to cudaEvent_t, so calls such as cudaEventRecord(ev) work unchanged.
// ---------------------------------------------------------------------------
class ScopedEvent {
public:
    ScopedEvent() { CUDA_CHECK(cudaEventCreate(&e_)); }
    ~ScopedEvent() { if (e_) (void)cudaEventDestroy(e_); }
    ScopedEvent(const ScopedEvent&)            = delete;
    ScopedEvent& operator=(const ScopedEvent&) = delete;
    operator cudaEvent_t() const { return e_; }
private:
    cudaEvent_t e_ = nullptr;
};

// ---------------------------------------------------------------------------
// ScopedStream: ownership of a cudaStream, parallel to ScopedEvent (created in the constructor, destroyed in the
// destructor, converts implicitly to cudaStream_t, so `kernel<<<g, b, 0, stream>>>` works unchanged).
//
// Deliberately cudaStreamCreate (blocking), not NonBlocking: a blocking stream still synchronises implicitly with
// the legacy default stream, so code that launches some kernels on the stream and some on the default stream stays
// correctly ordered and bit-identical.
// ---------------------------------------------------------------------------
class ScopedStream {
public:
    ScopedStream() { CUDA_CHECK(cudaStreamCreate(&s_)); }
    ~ScopedStream() { if (s_) (void)cudaStreamDestroy(s_); }
    ScopedStream(const ScopedStream&)            = delete;
    ScopedStream& operator=(const ScopedStream&) = delete;
    operator cudaStream_t() const { return s_; }
private:
    cudaStream_t s_ = nullptr;
};

template <typename T>
inline DeviceBuffer<T> make_device(size_t n)  { return DeviceBuffer<T>(n, MemKind::Device); }
template <typename T>
inline DeviceBuffer<T> make_managed(size_t n) { return DeviceBuffer<T>(n, MemKind::Managed); }

// A full host-side copy of the state. Buffer names are stored and must match one by one on restore.
struct Snapshot {
    std::vector<std::string>                 names;
    std::vector<std::vector<unsigned char>>  blobs;
    int step = 0;
    size_t total_bytes() const {
        size_t t = 0;
        for (const auto& b : blobs) t += b.size();
        return t;
    }
};

class BufferRegistry {
public:
    void add(const char* name, const IBuffer* b) { names_.push_back(name); bufs_.push_back(b); }
    size_t count() const { return bufs_.size(); }

    // Only buffers that currently hold memory are captured (some are allocated conditionally, e.g. Drude arrays).
    Snapshot capture(int step) const {
        Snapshot s;
        s.step = step;
        for (size_t i = 0; i < bufs_.size(); ++i) {
            const size_t nb = bufs_[i]->bytes();
            if (nb == 0 || bufs_[i]->raw_ptr() == nullptr) continue;
            s.names.push_back(names_[i]);
            s.blobs.emplace_back(nb);
            CUDA_CHECK(cudaMemcpy(s.blobs.back().data(), bufs_[i]->raw_ptr(), nb, cudaMemcpyDefault));
        }
        return s;
    }

    // Names and sizes must match; a mismatch means the set of state buffers changed, so throw rather than guess.
    void restore(const Snapshot& s) const {
        size_t j = 0;
        for (size_t i = 0; i < bufs_.size() && j < s.names.size(); ++i) {
            const size_t nb = bufs_[i]->bytes();
            if (nb == 0 || bufs_[i]->raw_ptr() == nullptr) continue;
            if (names_[i] != s.names[j] || nb != s.blobs[j].size()) {
                throw std::runtime_error("snapshot does not match the current set of buffers: " + names_[i]);
            }
            CUDA_CHECK(cudaMemcpy(bufs_[i]->raw_ptr(), s.blobs[j].data(), nb, cudaMemcpyDefault));
            ++j;
        }
        if (j != s.names.size()) throw std::runtime_error("snapshot restore is incomplete");
    }

private:
    std::vector<std::string>       names_;
    std::vector<const IBuffer*>    bufs_;
};

}  // namespace fdtd
