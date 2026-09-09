// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#ifndef BERBERIS_TEST_UTILS_ARM64_FP_ROUNDING_H_
#define BERBERIS_TEST_UTILS_ARM64_FP_ROUNDING_H_

#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <xmmintrin.h>

#include "gtest/gtest.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"

namespace berberis::fp_rounding_test {

// Set rounding through a decoded guest MSR, exercising the FPCR -> MXCSR map.
// Restore the full host environment even after an ASSERT aborts a test helper.
class ScopedFpcr {
 public:
  explicit ScopedFpcr(ThreadState& state) : state_(state), saved_(_mm_getcsr()) {}
  ~ScopedFpcr() { _mm_setcsr(saved_); }
  void Set(unsigned mode) {
    const uint32_t msr_fpcr_x0 = 0xd51b4400;
    state_.cpu.x[0] = uint64_t{mode} << 22;
    state_.cpu.insn_addr = ToGuestAddr(&msr_fpcr_x0);
    InterpretInsn(&state_);
    EXPECT_EQ(state_.cpu.cached_fpcr, mode << 22);
  }
 private:
  ThreadState& state_;
  unsigned saved_;
};

template <typename T>
void SetLanes(ThreadState& state, unsigned reg, T value) {
  for (unsigned offset = 0; offset < 16; offset += sizeof(T)) {
    memcpy(reinterpret_cast<char*>(&state.cpu.v[reg]) + offset, &value, sizeof(T));
  }
}

template <typename T>
void ExpectLanes(ThreadState& state, T value, unsigned lanes) {
  // Compare bits, including signed zero. Also check scalar and .4H upper clearing.
  __uint128_t expected = 0;
  for (unsigned lane = 0; lane < lanes; ++lane) {
    memcpy(reinterpret_cast<char*>(&expected) + lane * sizeof(T), &value, sizeof(T));
  }
  EXPECT_EQ(static_cast<uint64_t>(state.cpu.v[0]), static_cast<uint64_t>(expected));
  EXPECT_EQ(static_cast<uint64_t>(state.cpu.v[0] >> 64), static_cast<uint64_t>(expected >> 64));
}

// Literal expected binary16 encodings, in ARM RMode order: nearest, up, down,
// zero. They are independent of both the interpreter helper and host F16C.
template <typename Run>
void HalfConversions(ThreadState& state, Run run) {
  ScopedFpcr fpcr(state);
  struct Case { double input; uint16_t expected[4]; bool double_only = false; };
  const Case cases[] = {
      {0.0, {0, 0, 0, 0}},
      {1.0, {0x3c00, 0x3c00, 0x3c00, 0x3c00}},
      {0x1.003p0, {0x3c01, 0x3c01, 0x3c00, 0x3c00}},
      {0x1.002p0, {0x3c00, 0x3c01, 0x3c00, 0x3c00}},
      {0x1.006p0, {0x3c02, 0x3c02, 0x3c01, 0x3c01}},
      {0x1p-24, {1, 1, 1, 1}},
      {0x1p-25, {0, 1, 0, 0}},
      {0x1.001p-25, {1, 1, 0, 0}},
      {0x1.ffcp-15, {0x400, 0x400, 0x3ff, 0x3ff}},
      {65504.0, {0x7bff, 0x7bff, 0x7bff, 0x7bff}},
      {65520.0, {0x7c00, 0x7c00, 0x7bff, 0x7bff}},
      {0x1p32, {0x7c00, 0x7c00, 0x7bff, 0x7bff}},
      {0x1p-149, {0, 1, 0, 0}},
      {std::numeric_limits<double>::infinity(), {0x7c00, 0x7c00, 0x7c00, 0x7c00}},
      {std::numeric_limits<double>::quiet_NaN(), {0x7e00, 0x7e00, 0x7e00, 0x7e00}},
      // Adjacent FP64 values around FP16 midpoints collapse to an FP32 tie.
      {0x1.0020000000001p0, {0x3c01, 0x3c01, 0x3c00, 0x3c00}, true},
      {0x1.005ffffffffffp0, {0x3c01, 0x3c02, 0x3c01, 0x3c01}, true},
      {0x1p-1074, {0, 1, 0, 0}, true},
  };
  for (unsigned mode = 0; mode < 4; ++mode) {
    for (bool negative : {false, true}) {
      for (const auto& c : cases) {
        unsigned magnitude_mode = negative && (mode == 1 || mode == 2) ? 3 - mode : mode;
        uint16_t expected = c.expected[magnitude_mode] | (negative ? 0x8000 : 0);
        double value = negative ? -c.input : c.input;
        for (bool is_double : {false, true}) {
          if (c.double_only && !is_double) continue;
          SCOPED_TRACE(::testing::Message() << "mode=" << mode << " input=" << value
                                           << " double=" << is_double);
          fpcr.Set(mode);
          state.cpu.v[0] = ~__uint128_t{0};
          if (is_double) SetLanes(state, 1, value);
          else SetLanes(state, 1, static_cast<float>(value));
          // FCVT H0,S1 / FCVT H0,D1. The second must use interpreter fallback.
          ASSERT_TRUE(run(is_double ? 0x1e63c020 : 0x1e23c020, is_double));
          ExpectLanes(state, expected, 1);
          if (!is_double) {
            // FCVTN V0.4H,V1.4S, and FCVTN2 preserving the destination low half.
            state.cpu.v[0] = ~__uint128_t{0};
            ASSERT_TRUE(run(0x0e216820, false));
            ExpectLanes(state, expected, 4);
            ASSERT_TRUE(run(0x4e216820, false));
            ExpectLanes(state, expected, 8);
          }
        }
      }
    }
  }
}

template <typename Run>
void Frint(ThreadState& state, Run run) {
  ScopedFpcr fpcr(state);
  struct Case { double input; double nearest; double directed[4]; };
  const Case cases[] = {
      {2.75, 3, {3, 3, 2, 2}}, {-2.75, -3, {-3, -2, -3, -2}},
      {2.5, 2, {2, 3, 2, 2}}, {-2.5, -2, {-2, -2, -3, -2}},
      {3.5, 4, {4, 4, 3, 3}}, {-3.5, -4, {-4, -3, -4, -3}},
      {-0.25, -0.0, {-0.0, -0.0, -1, -0.0}},
      {-0.0, -0.0, {-0.0, -0.0, -0.0, -0.0}},
      {0.0, 0.0, {0, 0, 0, 0}},
  };
  for (unsigned mode = 0; mode < 4; ++mode) {
    for (const auto& c : cases) {
      for (unsigned opcode : {8, 14, 15}) {  // FRINTN / X / I
        for (unsigned type : {0, 1, 3}) {  // S / D / H
          SCOPED_TRACE(::testing::Message() << "mode=" << mode << " input=" << c.input
                                           << " opcode=" << opcode << " type=" << type);
          fpcr.Set(mode);
          double expected = opcode == 8 ? c.nearest : c.directed[mode];
          if (type == 1) SetLanes(state, 1, c.input);
          else if (type == 0) SetLanes(state, 1, static_cast<float>(c.input));
          else {
            // All these test inputs are exactly representable in FP16. Use
            // the separately tested guest conversion to prepare H1.
            SetLanes(state, 1, static_cast<float>(c.input));
            const uint32_t convert = 0x1e23c021;  // FCVT H1,S1
            state.cpu.insn_addr = ToGuestAddr(&convert);
            InterpretInsn(&state);
            SetLanes(state, 1, static_cast<uint16_t>(state.cpu.v[1]));
          }
          uint16_t half_expected = 0;
          if (type == 3) {
            unsigned magnitude = static_cast<unsigned>(std::fabs(expected));
            const uint16_t integers[] = {0, 0x3c00, 0x4000, 0x4200, 0x4400};
            half_expected = integers[magnitude] | (std::signbit(expected) ? 0x8000 : 0);
          }
          state.cpu.v[0] = ~__uint128_t{0};
          ASSERT_TRUE(run(0x1e204020 | (type << 22) | (opcode << 15), false));
          if (type == 1) ExpectLanes(state, expected, 1);
          else if (type == 0) ExpectLanes(state, static_cast<float>(expected), 1);
          else ExpectLanes(state, half_expected, 1);

          // Vector N / X / I encodings, both 64- and 128-bit vectors.
          uint32_t vector = opcode == 8 ? 0x0e218820 : opcode == 14 ? 0x2e219820 : 0x2ea19820;
          if (type == 1) vector |= 1u << 22;
          if (type == 3) vector ^= 0x00580000;  // FP16 two-register-misc namespace
          for (bool q : {false, true}) {
            if (type == 1 && !q) continue;
            ASSERT_TRUE(run(vector | (q ? 1u << 30 : 0), false));
            if (type == 1) ExpectLanes(state, expected, 2);
            else if (type == 0) ExpectLanes(state, static_cast<float>(expected), q ? 4 : 2);
            else ExpectLanes(state, half_expected, q ? 8 : 4);
          }
        }
      }
    }
  }
}

template <typename Run>
void HalfArithmetic(ThreadState& state, Run run) {
  ScopedFpcr fpcr(state);
  struct Case { unsigned scalar_op; uint32_t vector; uint16_t a, b, expected[4]; };
  const Case cases[] = {
      {2, 0x0e421420, 0x3c00, 0x1200, {0x3c01, 0x3c01, 0x3c00, 0x3c00}}, // add 3/4096
      {2, 0x0e421420, 0x3c00, 0x0c00, {0x3c00, 0x3c01, 0x3c00, 0x3c00}}, // add 1/4096
      {3, 0x0ec21420, 0x3c00, 0x8c00, {0x3c00, 0x3c01, 0x3c00, 0x3c00}}, // subtract -1/4096
      {0, 0x2e421c20, 0x3c01, 0x3c01, {0x3c02, 0x3c03, 0x3c02, 0x3c02}}, // multiply
      {1, 0x2e423c20, 0x3c00, 0x4200, {0x3555, 0x3556, 0x3555, 0x3555}}, // divide by 3
      {2, 0x0e421420, 0x7bff, 0x4c00, {0x7c00, 0x7c00, 0x7bff, 0x7bff}}, // overflow midpoint
      {0, 0x2e421c20, 0x0001, 0x3800, {0x0000, 0x0001, 0x0000, 0x0000}}, // underflow midpoint
  };
  for (unsigned mode = 0; mode < 4; ++mode) {
    for (const auto& c : cases) {
      for (bool negative : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "mode=" << mode << " op=" << c.scalar_op
                                         << " negative=" << negative << " a=" << c.a);
        fpcr.Set(mode);
        unsigned magnitude_mode = negative && (mode == 1 || mode == 2) ? 3 - mode : mode;
        uint16_t expected = c.expected[magnitude_mode] | (negative ? 0x8000 : 0);
        SetLanes(state, 1, static_cast<uint16_t>(c.a ^ (negative ? 0x8000 : 0)));
        SetLanes(state, 2, static_cast<uint16_t>(c.b ^ (negative && c.scalar_op >= 2 ? 0x8000 : 0)));
        ASSERT_TRUE(run(0x1ee20820 | (c.scalar_op << 12), false));
        ExpectLanes(state, expected, 1);
        for (bool q : {false, true}) {
          ASSERT_TRUE(run(c.vector | (q ? 1u << 30 : 0), false));
          ExpectLanes(state, expected, q ? 8 : 4);
        }
      }
    }
  }
}

}  // namespace berberis::fp_rounding_test
#endif  // BERBERIS_TEST_UTILS_ARM64_FP_ROUNDING_H_
