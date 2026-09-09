// Copyright 2026 The Digitalis Authors
// SPDX-License-Identifier: Apache-2.0

#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "gtest/gtest.h"
#include "berberis/base/config_globals.h"
#include "berberis/kernel_api/sys_mman_emulation.h"

namespace berberis {
namespace {

bool IsUnreserved(void* address) {
  std::ifstream smaps("/proc/self/smaps");
  std::string line;
  bool selected = false;
  while (std::getline(smaps, line)) {
    unsigned long begin, end;
    if (sscanf(line.c_str(), "%lx-%lx", &begin, &end) == 2) {
      auto value = reinterpret_cast<unsigned long>(address);
      selected = begin <= value && value < end;
    } else if (selected && line.starts_with("VmFlags:")) {
      std::istringstream flags(line);
      std::string flag;
      while (flags >> flag) if (flag == "nr") return true;
      return false;
    }
  }
  ADD_FAILURE() << "mapping absent from /proc/self/smaps";
  return false;
}

TEST(Arm64MmapNoreserveTest, PrivateAnonymousReservationUsesConfiguredPolicy) {
  const size_t page = getpagesize();
  void* memory = MmapForGuest(nullptr, page, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(memory, MAP_FAILED);
  EXPECT_EQ(IsUnreserved(memory), IsConfigFlagSet(kAndroidMmapNoreserve));
  EXPECT_EQ(MunmapForGuest(memory, page), 0);
}

TEST(Arm64MmapNoreserveTest, SharedAnonymousMappingRetainsAccounting) {
  const size_t page = getpagesize();
  void* memory = MmapForGuest(nullptr, page, PROT_READ | PROT_WRITE,
                             MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(memory, MAP_FAILED);
  EXPECT_FALSE(IsUnreserved(memory));
  EXPECT_EQ(MunmapForGuest(memory, page), 0);
}

TEST(Arm64MmapNoreserveTest, PrivateFileMappingRetainsAccounting) {
  const size_t page = getpagesize();
  FILE* file = tmpfile();
  ASSERT_NE(file, nullptr);
  ASSERT_EQ(ftruncate(fileno(file), page), 0);
  void* memory = MmapForGuest(nullptr, page, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE, fileno(file), 0);
  ASSERT_NE(memory, MAP_FAILED);
  EXPECT_FALSE(IsUnreserved(memory));
  EXPECT_EQ(MunmapForGuest(memory, page), 0);
  fclose(file);
}

TEST(Arm64MmapNoreserveTest, UnrealSizedArenaReservesAddressSpaceWithoutCommittingRam) {
  if (!IsConfigFlagSet(kAndroidMmapNoreserve)) GTEST_SKIP() << "opt-in policy is disabled";
  // NTE's startup request. Touch only two pages, regardless of arena size.
  constexpr size_t size = 76ULL << 30;
  void* memory = MmapForGuest(nullptr, size, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(memory, MAP_FAILED);
  EXPECT_TRUE(IsUnreserved(memory));
  auto* bytes = static_cast<volatile unsigned char*>(memory);
  bytes[0] = 0x12;
  bytes[size - 1] = 0x34;
  EXPECT_EQ(bytes[0], 0x12);
  EXPECT_EQ(bytes[size - 1], 0x34);
  EXPECT_EQ(MunmapForGuest(memory, size), 0);
}

}  // namespace
}  // namespace berberis
