// Copyright 2026 The Droidloom Authors
// SPDX-License-Identifier: Apache-2.0

#include "gtest/gtest.h"

#include <signal.h>
#include <elf.h>
#include <sys/mman.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>

#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_os_primitives/guest_signal.h"
#include "berberis/guest_os_primitives/guest_signal_arch.h"
#include "berberis/guest_os_primitives/guest_thread_manager.h"
#include "berberis/kernel_api/sys_ptrace_emulation.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime/execute_guest.h"
#include "berberis/runtime_primitives/interpret_helpers.h"
#include "berberis/runtime_primitives/translation_cache.h"

namespace berberis {
namespace {

constexpr uint32_t kBrk = 0xd4200020;  // brk #1
siginfo_t g_received;

void CaptureSignal(int, siginfo_t* info, void*) { g_received = *info; }

class ScopedAction {
 public:
  ScopedAction() {
    struct sigaction action {};
    action.sa_sigaction = CaptureSignal;
    action.sa_flags = SA_SIGINFO;
    sigemptyset(&action.sa_mask);
    installed_ = sigaction(SIGTRAP, &action, &saved_) == 0;
  }
  ~ScopedAction() { if (installed_) sigaction(SIGTRAP, &saved_, nullptr); }
  bool installed() const { return installed_; }
 private:
  bool installed_ = false;
  struct sigaction saved_ {};
};

// Kill/reap only the child created by this test, including on fatal assertions.
class ScopedChild {
 public:
  explicit ScopedChild(pid_t pid) : pid_(pid) {}
  ~ScopedChild() {
    if (pid_ > 0) {
      kill(pid_, SIGKILL);
      // TRACEEXIT can leave an already-dying child in a ptrace stop. Release
      // that stop as well; SIGKILL alone need not complete its exit.
      ptrace(PTRACE_CONT, pid_, nullptr, nullptr);
      int status;
      while (true) {
        pid_t result = waitpid(pid_, &status, 0);
        if (result < 0 && errno == EINTR) continue;
        if (result < 0 || WIFEXITED(status) || WIFSIGNALED(status)) break;
        ptrace(PTRACE_CONT, pid_, nullptr, reinterpret_cast<void*>(SIGKILL));
      }
    }
  }
  void Reaped() { pid_ = -1; }
 private:
  pid_t pid_;
};

TEST(Arm64BreakpointPtrace, BreakpointHasArchitecturalSiginfo) {
  ScopedAction restore;
  ASSERT_TRUE(restore.installed());
  g_received = {};
  BreakpointInsn(ToGuestAddr(&kBrk));
  EXPECT_EQ(g_received.si_signo, SIGTRAP);
  EXPECT_EQ(g_received.si_code, TRAP_BRKPT);
  EXPECT_EQ(g_received.si_errno, 0);
  EXPECT_EQ(g_received.si_addr, &kBrk);
}

TEST(Arm64BreakpointPtrace, SoftwareSignalStaysSoftwareSignal) {
  ScopedAction restore;
  ASSERT_TRUE(restore.installed());
  g_received = {};
  ASSERT_EQ(raise(SIGTRAP), 0);
  EXPECT_EQ(g_received.si_signo, SIGTRAP);
  EXPECT_LE(g_received.si_code, 0);
  EXPECT_EQ(g_received.si_pid, getpid());
  EXPECT_EQ(g_received.si_uid, getuid());
}

TEST(Arm64BreakpointPtrace, TracerSeesBreakpointAndExitEvent) {
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    alarm(10);
    if (PtraceForGuest(PTRACE_TRACEME, 0, nullptr, nullptr) != 0) _exit(90);
    raise(SIGSTOP);
    BreakpointInsn(ToGuestAddr(&kBrk));
    _exit(23);
  }
  ScopedChild cleanup(child);
  int status;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFSTOPPED(status)) << status;
  ASSERT_EQ(WSTOPSIG(status), SIGSTOP);

  siginfo_t info {};
  ASSERT_EQ(PtraceForGuest(PTRACE_GETSIGINFO, child, nullptr, &info), 0) << errno;
  EXPECT_EQ(info.si_signo, SIGSTOP);
  EXPECT_LE(info.si_code, 0);
  EXPECT_EQ(info.si_pid, child);

  ASSERT_EQ(PtraceForGuest(PTRACE_SETOPTIONS, child, nullptr,
                          reinterpret_cast<void*>(PTRACE_O_TRACEEXIT)), 0);
  ASSERT_EQ(PtraceForGuest(PTRACE_CONT, child, nullptr, nullptr), 0);
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFSTOPPED(status));
  ASSERT_EQ(WSTOPSIG(status), SIGTRAP);
  ASSERT_EQ(PtraceForGuest(PTRACE_GETSIGINFO, child, nullptr, &info), 0) << errno;
  EXPECT_EQ(info.si_code, TRAP_BRKPT);
  EXPECT_EQ(info.si_addr, &kBrk);

  // Suppress the trap and inspect the real kernel exit-event payload.
  ASSERT_EQ(PtraceForGuest(PTRACE_CONT, child, nullptr, nullptr), 0);
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFSTOPPED(status));
  ASSERT_EQ(static_cast<unsigned>(status) >> 16, PTRACE_EVENT_EXIT);
  unsigned long event = 0;
  ASSERT_EQ(PtraceForGuest(PTRACE_GETEVENTMSG, child, nullptr, &event), 0) << errno;
  EXPECT_EQ(event, 23UL << 8);
  ASSERT_EQ(PtraceForGuest(PTRACE_CONT, child, nullptr, nullptr), 0);
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  cleanup.Reaped();
  EXPECT_EQ(WEXITSTATUS(status), 23);
}

TEST(Arm64BreakpointPtrace, QueryErrorsComeFromKernel) {
  for (int request : {PTRACE_GETSIGINFO, PTRACE_GETEVENTMSG, PTRACE_GETREGSET,
                      PTRACE_SETREGSET}) {
    errno = 0;
    EXPECT_EQ(PtraceForGuest(request, 0, nullptr, nullptr), -1);
    EXPECT_EQ(errno, ESRCH);
  }
}

// Execute real ARM64 instructions through the runtime, with a real ARM64
// handler. It copies the first 32 siginfo bytes and the saved PC, then advances
// that PC past BRK. The literal ABI offset 440 is Linux ARM64 ucontext.pc.
void RunGuestSignal(bool software) {
  alarm(10);
  InitBerberis();
  alignas(16) uint8_t stack[65536];
  alignas(16) uint64_t received[5] {};
  const uint32_t code[] = {0xd4200020, 0x14000001}; // brk #1; b stop
  const uint32_t handler[] = {
      0xa9401023, // ldp x3,x4,[x1]
      0xa9001263, // stp x3,x4,[x19]
      0xa9411023, // ldp x3,x4,[x1,#16]
      0xa9011263, // stp x3,x4,[x19,#16]
      0xf940dc43, // ldr x3,[x2,#440]
      0xf9001263, // str x3,[x19,#32]
      0x91001063, // add x3,x3,#4
      0xf900dc43, // str x3,[x2,#440]
      0xd65f03c0, // ret
  };
  auto* shadow = GuestMapShadow::GetInstance();
  shadow->SetExecutable(ToGuestAddr(code), sizeof(code));
  shadow->SetExecutable(ToGuestAddr(handler), sizeof(handler));
  Guest_sigaction action {};
  action.guest_sa_sigaction = ToGuestAddr(handler);
  action.sa_flags = SA_SIGINFO;
  int error = 0;
  ASSERT_TRUE(SetGuestSignalHandler(SIGTRAP, &action, nullptr, &error));
  GuestThread* thread = GetCurrentGuestThread();
  auto& cpu = thread->state()->cpu;
  cpu.sp = ToGuestAddr(stack + sizeof(stack));
  cpu.x[19] = ToGuestAddr(received);
  cpu.insn_addr = ToGuestAddr(code);
  if (software) {
    siginfo_t info {};
    info.si_signo = SIGTRAP;
    info.si_code = SI_QUEUE;
    info.si_pid = getpid();
    info.si_uid = getuid();
    info.si_value.sival_ptr = reinterpret_cast<void*>(0x123456789abcdef0ULL);
    thread->TestAndEnablePendingSignals();
    thread->SetSignalFromHost(info);
    thread->ProcessAndDisablePendingSignals();
    EXPECT_EQ(memcmp(received, &info, 32), 0);
  } else {
    GuestAddr stop = ToGuestAddr(code + 2);
    TranslationCache::GetInstance()->SetStop(stop);
    ExecuteGuest(thread->state());
    siginfo_t info {};
    memcpy(&info, received, 32);
    EXPECT_EQ(info.si_code, TRAP_BRKPT);
    EXPECT_EQ(info.si_addr, code);
    EXPECT_EQ(received[4], ToGuestAddr(code));
    EXPECT_EQ(cpu.insn_addr, stop);
  }
}

TEST(Arm64BreakpointPtrace, GuestHandlerCanResumeAfterBrk) {
  EXPECT_EXIT({ RunGuestSignal(false); _exit(testing::Test::HasFailure() ? 1 : 0); },
              testing::ExitedWithCode(0), "");
}

TEST(Arm64BreakpointPtrace, GuestSoftwareTrapPreservesSenderAndValue) {
  EXPECT_EXIT({ RunGuestSignal(true); _exit(testing::Test::HasFailure() ? 1 : 0); },
              testing::ExitedWithCode(0), "");
}

struct Arm64UserRegs {
  uint64_t x[31];
  uint64_t sp;
  uint64_t pc;
  uint64_t pstate;
};
static_assert(sizeof(Arm64UserRegs) == 272);

// This fixture runs real ARM64 code in its own child. Glibc has no Android
// native-bridge TLS slot: the parent saves/publishes/restores that one word
// exclusively while the child is stopped. No host TLS state is changed while
// executing, and no production discovery/test hook is introduced.
void RunGuestRegset() {
  struct PublishedState { uintptr_t header; uintptr_t state; uint64_t sp; } published {};
  int pipefd[2];
  ASSERT_EQ(pipe(pipefd), 0);
  const uint32_t code[] = {
      0xd4200020, // brk #1
      0xd53b4201, // mrs x1,nzcv
      0x91000400, // add x0,x0,#1
      0x14000001, // b stop
  };
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    close(pipefd[0]);
    alarm(15);
    InitBerberis();
    alignas(16) uint8_t stack[65536];
    GuestThread* thread = GetCurrentGuestThread();
    auto& cpu = thread->state()->cpu;
    for (unsigned i = 0; i < 31; ++i) cpu.x[i] = 0x100000000ULL + i;
    cpu.sp = ToGuestAddr(stack + sizeof(stack));
    cpu.insn_addr = ToGuestAddr(code);
    cpu.flags = CPUState::kFlagNegative | CPUState::kFlagCarry;
    cpu.cached_fpcr = 0x01000000;
    cpu.v[5] = 0xabcdef0123456789ULL;
    published.header = reinterpret_cast<uintptr_t>(GetThreadStateStorage(*thread->state()));
    published.state = reinterpret_cast<uintptr_t>(thread->state());
    published.sp = cpu.sp;
    if (write(pipefd[1], &published, sizeof(published)) != sizeof(published)) _exit(90);
    close(pipefd[1]);
    GuestMapShadow::GetInstance()->SetExecutable(ToGuestAddr(code), sizeof(code));
    TranslationCache::GetInstance()->SetStop(ToGuestAddr(code + 4));
    if (PtraceForGuest(PTRACE_TRACEME, 0, nullptr, nullptr) != 0) _exit(91);
    raise(SIGSTOP);
    ExecuteGuest(thread->state());
    if (cpu.x[0] != 41 || cpu.x[1] != 0x50000000 || cpu.x[28] != 0x76543210 ||
        cpu.sp != published.sp || cpu.insn_addr != ToGuestAddr(code + 4) ||
        cpu.flags != (CPUState::kFlagZero | CPUState::kFlagOverflow) ||
        cpu.cached_fpcr != 0x01000000 || cpu.v[5] != 0xabcdef0123456789ULL) _exit(92);
    _exit(0);
  }
  ScopedChild cleanup(child);
  close(pipefd[1]);
  ASSERT_EQ(read(pipefd[0], &published, sizeof(published)),
            static_cast<ssize_t>(sizeof(published)));
  close(pipefd[0]);
  int status;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFSTOPPED(status));
  ASSERT_EQ(WSTOPSIG(status), SIGSTOP);
  Arm64UserRegs regs {};
  iovec iov {&regs, sizeof(regs)};
  void* note = reinterpret_cast<void*>(NT_PRSTATUS);
  // An asynchronous software stop must not expose stale guest registers.
  EXPECT_EQ(PtraceForGuest(PTRACE_GETREGSET, child, note, &iov), -1);
  EXPECT_EQ(errno, EIO);
  ASSERT_EQ(PtraceForGuest(PTRACE_CONT, child, nullptr, nullptr), 0);
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFSTOPPED(status));
  ASSERT_EQ(WSTOPSIG(status), SIGTRAP);

  user_regs_struct host {};
  ASSERT_EQ(ptrace(PTRACE_GETREGS, child, nullptr, &host), 0);
  uintptr_t tls_slot = host.fs_base + 10 * sizeof(uintptr_t);
  uintptr_t saved_slot;
  ASSERT_EQ(syscall(__NR_ptrace, PTRACE_PEEKDATA, child, tls_slot, &saved_slot), 0);
#if !defined(__BIONIC__)
  ASSERT_EQ(syscall(__NR_ptrace, PTRACE_POKEDATA, child, tls_slot, published.header), 0);
#else
  ASSERT_EQ(saved_slot, published.header);
#endif
  ASSERT_EQ(PtraceForGuest(PTRACE_GETREGSET, child, note, &iov), 0) << errno;
  EXPECT_EQ(iov.iov_len, 272U);
  for (unsigned i = 0; i < 31; ++i) EXPECT_EQ(regs.x[i], 0x100000000ULL + i);
  EXPECT_EQ(regs.sp, published.sp);
  EXPECT_EQ(regs.pc, ToGuestAddr(code));
  EXPECT_EQ(regs.pstate, 0xa0000000U);

  // Linux's partial/oversized/zero-length iovec semantics and error paths.
  uint64_t first_two[2] {0, 0xdeadbeef};
  iovec partial {first_two, 8};
  EXPECT_EQ(PtraceForGuest(PTRACE_GETREGSET, child, note, &partial), 0);
  EXPECT_EQ(first_two[0], regs.x[0]);
  EXPECT_EQ(first_two[1], 0xdeadbeefU);
  partial = {nullptr, 0};
  EXPECT_EQ(PtraceForGuest(PTRACE_GETREGSET, child, note, &partial), 0);
  partial = {&regs, sizeof(regs) + 8};
  EXPECT_EQ(PtraceForGuest(PTRACE_GETREGSET, child, note, &partial), 0);
  EXPECT_EQ(partial.iov_len, sizeof(regs));
  partial = {&regs, 7};
  EXPECT_EQ(PtraceForGuest(PTRACE_GETREGSET, child, note, &partial), -1);
  EXPECT_EQ(errno, EINVAL);
  EXPECT_EQ(partial.iov_len, 7U);
  for (int request : {PTRACE_GETREGSET, PTRACE_SETREGSET}) {
    EXPECT_EQ(PtraceForGuest(request, child, note, reinterpret_cast<void*>(1)), -1);
    EXPECT_EQ(errno, EFAULT);
    partial = {reinterpret_cast<void*>(1), 8};
    EXPECT_EQ(PtraceForGuest(request, child, note, &partial), -1);
    EXPECT_EQ(errno, EFAULT);
    EXPECT_EQ(partial.iov_len, 8U);
    EXPECT_EQ(PtraceForGuest(request, child, reinterpret_cast<void*>(0x404), &iov), -1);
    EXPECT_EQ(errno, EINVAL);
  }
  void* read_only = mmap(nullptr, 4096, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(read_only, MAP_FAILED);
  partial = {read_only, sizeof(regs)};
  EXPECT_EQ(PtraceForGuest(PTRACE_GETREGSET, child, note, &partial), -1);
  EXPECT_EQ(errno, EFAULT);
  EXPECT_EQ(munmap(read_only, 4096), 0);

  // Invalid published state must never be interpreted as guest registers.
  uintptr_t signature;
  ASSERT_EQ(syscall(__NR_ptrace, PTRACE_PEEKDATA, child, published.header, &signature), 0);
  ASSERT_EQ(syscall(__NR_ptrace, PTRACE_POKEDATA, child, published.header, 0), 0);
  EXPECT_EQ(PtraceForGuest(PTRACE_GETREGSET, child, note, &iov), -1);
  EXPECT_EQ(errno, EIO);
  ASSERT_EQ(syscall(__NR_ptrace, PTRACE_POKEDATA, child, published.header, signature), 0);

  // Partial writes preserve all other registers; all-ones data is not errno.
  uint64_t replacement = UINT64_MAX;
  partial = {&replacement, sizeof(replacement)};
  ASSERT_EQ(PtraceForGuest(PTRACE_SETREGSET, child, note, &partial), 0);
  ASSERT_EQ(PtraceForGuest(PTRACE_GETREGSET, child, note, &iov), 0);
  EXPECT_EQ(regs.x[0], UINT64_MAX);
  EXPECT_EQ(regs.x[1], 0x100000001ULL);
  // Refuse unrepresented PSTATE modes without writing any GPRs.
  regs.x[0] = 999;
  regs.pstate |= 1;
  EXPECT_EQ(PtraceForGuest(PTRACE_SETREGSET, child, note, &iov), -1);
  EXPECT_EQ(errno, EINVAL);
  ASSERT_EQ(PtraceForGuest(PTRACE_GETREGSET, child, note, &iov), 0);
  EXPECT_EQ(regs.x[0], UINT64_MAX);
  EXPECT_EQ(regs.pstate, 0xa0000000U);

  regs.x[0] = 40;
  regs.x[28] = 0x76543210;
  regs.pc += 4;
  regs.pstate = 0x50000000;
  ASSERT_EQ(PtraceForGuest(PTRACE_SETREGSET, child, note, &iov), 0) << errno;
  Arm64UserRegs reread {};
  iovec reread_iov {&reread, sizeof(reread)};
  ASSERT_EQ(PtraceForGuest(PTRACE_GETREGSET, child, note, &reread_iov), 0);
  EXPECT_EQ(memcmp(&regs, &reread, sizeof(regs)), 0);
  // Restore Glibc's original TLS word before executing any host code.
  ASSERT_EQ(syscall(__NR_ptrace, PTRACE_POKEDATA, child, tls_slot, saved_slot), 0);
  ASSERT_EQ(PtraceForGuest(PTRACE_CONT, child, nullptr, nullptr), 0);
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status)) << status;
  cleanup.Reaped();
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(Arm64BreakpointPtrace, GuestRegsetReadWriteAndResume) {
  // Only the child initializes the runtime, so the test process needs no
  // extra isolation and can report all assertions normally.
  RunGuestRegset();
}

}  // namespace
}  // namespace berberis
