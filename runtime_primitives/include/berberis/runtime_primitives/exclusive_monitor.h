/*
 * Copyright (C) 2026 The Droidloom contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef BERBERIS_RUNTIME_PRIMITIVES_EXCLUSIVE_MONITOR_H_
#define BERBERIS_RUNTIME_PRIMITIVES_EXCLUSIVE_MONITOR_H_

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "berberis/guest_state/guest_addr.h"

namespace berberis {

// The ARM64 exclusive monitor, shared by the interpreter and both translators.
//
// Comparing the value alone cannot tell "unchanged" from "changed and changed
// back" (A -> B -> A), which a real monitor rejects and untagged lock-free lists
// rely on. So every 16-byte granule maps to a version that each successful
// store-exclusive advances, and a store-exclusive needs the version its
// load-exclusive saw.
//
// Versions are even. A store-exclusive holds the version at odd while it
// compares and swaps the guest memory, so the check and the store are one step
// for every other exclusive. Loads only read the version: they never make
// another thread's store fail. Granules that share a version only cause a
// store to fail spuriously, which the architecture allows.
//
// Plain stores and LSE atomics do not advance the version; the value comparison
// catches those.
class ExclusiveMonitor {
 public:
  // Generated code finds the version at
  //   Versions() + ((addr >> kAddressShift) & kOffsetMask)
  static constexpr int8_t kAddressShift = 1;
  static constexpr int32_t kOffsetMask = 0x1FFF8;

  static void* Versions() { return versions_; }

  // Read it before the guest memory. A store in progress reads as the version
  // before it, which no longer matches once that store succeeds.
  static uint64_t Load(GuestAddr addr) {
    return Version(addr).load(std::memory_order_acquire) & ~uint64_t{1};
  }

  static bool TryLock(GuestAddr addr, uint64_t version) {
    return Version(addr).compare_exchange_strong(version, version + 1);
  }

  static void Unlock(GuestAddr addr, uint64_t version, bool stored) {
    Version(addr).store(stored ? version + 2 : version, std::memory_order_release);
  }

 private:
  static std::atomic<uint64_t>& Version(GuestAddr addr) {
    return versions_[((addr >> kAddressShift) & kOffsetMask) / sizeof(uint64_t)];
  }

  alignas(64) static inline std::atomic<uint64_t> versions_[kOffsetMask / sizeof(uint64_t) + 1];
};

}  // namespace berberis

#endif  // BERBERIS_RUNTIME_PRIMITIVES_EXCLUSIVE_MONITOR_H_
