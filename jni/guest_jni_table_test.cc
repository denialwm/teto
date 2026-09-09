// Copyright 2026 The Droidloom Authors
// SPDX-License-Identifier: Apache-2.0

#include "guest_jni_table.h"

#include "gtest/gtest.h"

#include <sys/uio.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <map>

namespace berberis {
namespace {

jclass HostFindClass(JNIEnv*, const char*) { return reinterpret_cast<jclass>(0x1234); }
jclass GuestFindClass(JNIEnv*, const char*) { return reinterpret_cast<jclass>(0x5678); }

TEST(GuestJniTable, CopiesAllSlotsToAnIsolatedReadOnlyPage) {
  JNINativeInterface host {};
  host.FindClass = HostFindClass;
  GuestJniTable guest(host);
  ASSERT_NE(guest.table(), &host);
  EXPECT_TRUE(IsAlignedPageSize(reinterpret_cast<uintptr_t>(guest.table())));
  EXPECT_EQ(memcmp(guest.table(), &host, sizeof(host)), 0);
  EXPECT_EQ(guest.table()->FindClass(nullptr, "x"), reinterpret_cast<jclass>(0x1234));

  auto replacement = GuestFindClass;
  iovec local {&replacement, sizeof(replacement)};
  iovec remote {const_cast<decltype(host.FindClass)*>(&guest.table()->FindClass),
                sizeof(replacement)};
  EXPECT_EQ(process_vm_writev(getpid(), &local, 1, &remote, 1, 0), -1);
  EXPECT_EQ(errno, EFAULT);
}

TEST(GuestJniTable, GuestHookDoesNotOverwriteHostCallback) {
  JNINativeInterface host {};
  host.FindClass = HostFindClass;
  GuestJniTable guest(host);
  auto* writable = const_cast<JNINativeInterface*>(guest.table());
  ASSERT_EQ(mprotect(writable, AlignUpPageSize(sizeof(*writable)), PROT_READ | PROT_WRITE), 0);
  writable->FindClass = GuestFindClass;
  JNIEnv guest_env {guest.table()};
  JNIEnv host_env {&host};
  EXPECT_EQ(guest_env.FindClass("x"), reinterpret_cast<jclass>(0x5678));
  EXPECT_EQ(host_env.FindClass("x"), reinterpret_cast<jclass>(0x1234));
  EXPECT_EQ(host.FindClass, HostFindClass);
}

TEST(GuestJniTable, SharesGuestHooksOnlyWithinTheSameHostTable) {
  JNINativeInterface first {};
  first.FindClass = HostFindClass;
  JNINativeInterface second = first;
  std::map<const JNINativeInterface*, GuestJniTable> tables;
  auto [one, created] = tables.try_emplace(&first, first);
  EXPECT_TRUE(created);
  auto [same, repeated] = tables.try_emplace(&first, first);
  EXPECT_FALSE(repeated);
  auto [other, distinct] = tables.try_emplace(&second, second);
  EXPECT_TRUE(distinct);
  EXPECT_EQ(one->second.table(), same->second.table());
  EXPECT_NE(one->second.table(), other->second.table());
  auto* writable = const_cast<JNINativeInterface*>(one->second.table());
  ASSERT_EQ(mprotect(writable, AlignUpPageSize(sizeof(*writable)), PROT_READ | PROT_WRITE), 0);
  writable->FindClass = GuestFindClass;
  EXPECT_EQ(same->second.table()->FindClass, GuestFindClass);
  EXPECT_EQ(other->second.table()->FindClass, HostFindClass);
  EXPECT_EQ(first.FindClass, HostFindClass);
  EXPECT_EQ(second.FindClass, HostFindClass);
}

}  // namespace
}  // namespace berberis
