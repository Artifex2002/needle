#ifndef NEEDLE_ALLOCATION_STATS_PYBIND_H
#define NEEDLE_ALLOCATION_STATS_PYBIND_H
#include <pybind11/pybind11.h>
#include "allocation_stats.h"

namespace needle {
inline pybind11::dict AllocationStatsDict(const AllocationSnapshot& s) {
  pybind11::dict d;
  d["live_bytes"] = s.live_bytes;
  d["peak_bytes"] = s.peak_bytes;
  d["live_allocations"] = s.live_allocations;
  d["peak_allocations"] = s.peak_allocations;
  d["total_allocations"] = s.total_allocations;
  d["total_frees"] = s.total_frees;
  d["failed_allocations"] = s.failed_allocations;
  d["failed_frees"] = s.failed_frees;
  d["peak_epoch"] = s.peak_epoch;
  return d;
}
}  // namespace needle
#endif
