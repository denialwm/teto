// Copyright 2026 The Droidloom Authors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <jni.h>

#include <cstring>

#include "berberis/base/mmap.h"

namespace berberis {

// JNIEnv is a pointer to an ABI-specific function table. Sharing the table
// itself lets a guest-installed ARM callback become a host x86 call target.
// Keep one guest table per host table, on its own page so a guest mprotect of
// this table cannot alter unrelated runtime allocations. Native function
// pointers initially retain their registered guest-call trampolines; guest
// replacements stay guest-side. This is not a bridge for hooks into host ART.
class GuestJniTable {
 public:
  explicit GuestJniTable(const JNINativeInterface& host) : storage_(sizeof(host)) {
    memcpy(storage_.data(), &host, sizeof(host));
    MprotectOrDie(storage_.data(), storage_.size(), PROT_READ);
  }

  const JNINativeInterface* table() {
    return static_cast<const JNINativeInterface*>(storage_.data());
  }

 private:
  ScopedMmap storage_;
};

}  // namespace berberis
