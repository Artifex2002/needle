#ifndef NEEDLE_ALLOCATION_STATS_H
#define NEEDLE_ALLOCATION_STATS_H

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace needle {

// Payload bytes owned by backend Array handles. Views share the handle; external
// NumPy buffers, allocator padding, CUDA contexts and events are outside scope.
struct AllocationSnapshot {
  uint64_t live_bytes = 0, peak_bytes = 0;
  uint64_t live_allocations = 0, peak_allocations = 0;
  uint64_t total_allocations = 0, total_frees = 0;
  uint64_t failed_allocations = 0, failed_frees = 0, peak_epoch = 0;
};

class AllocationStats {
 public:
  void allocated(size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    values_.live_bytes += bytes;
    ++values_.live_allocations;
    ++values_.total_allocations;
    values_.peak_bytes = std::max(values_.peak_bytes, values_.live_bytes);
    values_.peak_allocations = std::max(values_.peak_allocations, values_.live_allocations);
  }
  void freed(size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    values_.live_bytes -= bytes;
    --values_.live_allocations;
    ++values_.total_frees;
  }
  void allocation_failed() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++values_.failed_allocations;
  }
  void free_failed() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++values_.failed_frees;
  }
  AllocationSnapshot snapshot() {
    std::lock_guard<std::mutex> lock(mutex_);
    return values_;
  }
  AllocationSnapshot reset_peak() {
    std::lock_guard<std::mutex> lock(mutex_);
    // Never zero live counts: existing weights/inputs still own their storage.
    values_.peak_bytes = values_.live_bytes;
    values_.peak_allocations = values_.live_allocations;
    ++values_.peak_epoch;
    return values_;
  }
 private:
  std::mutex mutex_;
  AllocationSnapshot values_;
};

inline size_t CheckedAllocationBytes(size_t count, size_t item_size) {
  if (count > std::numeric_limits<size_t>::max()/item_size)
    throw std::overflow_error("backend allocation byte size overflow");
  return count*item_size;
}

}  // namespace needle
#endif
