#
# This file is distributed under the MIT License. See LICENSE.md for details.
#

# RUN: llvm-mc -triple=x86_64-pc-linux-gnu -filetype=obj %s -o %t.o
# RUN: ld.lld -e _start %t.o -o %t
# RUN: %root/bin/revng quick artifact emit-tagless-c-as-single-file %t | FileCheck %s --check-prefixes=CHECK,NARROW
# RUN: llvm-mc -triple=x86_64-pc-linux-gnu -filetype=obj -defsym=BOUNDED64=1 %s -o %t.o
# RUN: ld.lld -e _start %t.o -o %t.bounded64
# RUN: %root/bin/revng quick artifact emit-tagless-c-as-single-file %t.bounded64 | FileCheck %s --check-prefixes=CHECK,FULL
# RUN: llvm-mc -triple=x86_64-pc-linux-gnu -filetype=obj -defsym=WRITABLE=1 %s -o %t.o
# RUN: ld.lld -e _start %t.o -o %t.writable
# RUN: %root/bin/revng quick artifact emit-tagless-c-as-single-file %t.writable | FileCheck %s --check-prefix=MEMORY

# The selector is checked and zero-extended at 32 bits before indexing an
# immutable table of 64-bit addresses. The emitted switch must retain that
# truncation and label each arithmetic operation with its selector value.
# This is the compiler form of switch ((uint32_t) x64_bits).

# CHECK-LABEL: dispatch(
# NARROW: switch ((generic32_t) argument_0) {
# FULL: switch (argument_0) {
# CHECK-NEXT: case 0U{{L?}}:
# CHECK-NEXT: {{.*}} = argument_2 + argument_1;
# CHECK: case 1U{{L?}}:
# CHECK-NEXT: {{.*}} = argument_1 - argument_2;
# CHECK: case 2U{{L?}}:
# CHECK-NEXT: {{.*}} = argument_2 * argument_1;
# CHECK: case 3U{{L?}}:
# CHECK-NEXT: {{.*}} = argument_2 ^ argument_1;
# CHECK: case 4U{{L?}}:
# CHECK-NEXT: {{.*}} = argument_1 << 3UL;
# CHECK: case 5U{{L?}}:
# CHECK-NEXT: {{.*}} = argument_2 >> 2UL;
# CHECK-NOT: case
# CHECK-LABEL: _start(

# Writable jump tables must keep switching on the loaded address.
# MEMORY-LABEL: dispatch(
# MEMORY: switch (*(generic64_t *)
# MEMORY-NOT: case 0U:
# MEMORY-LABEL: _start(

.intel_syntax noprefix
.text
.globl dispatch
.type dispatch, @function
dispatch:
.ifdef BOUNDED64
  cmp rdi, 5
.else
  cmp edi, 5
.endif
  ja .Ldefault
.ifndef BOUNDED64
  mov edi, edi
.endif
  jmp qword ptr [.Ltable + rdi * 8]
.Lzero:
  lea rax, [rsi + rdx]
  ret
.Lone:
  mov rax, rsi
  sub rax, rdx
  ret
.Ltwo:
  mov rax, rsi
  imul rax, rdx
  ret
.Lthree:
  mov rax, rdx
  xor rax, rsi
  ret
.Lfour:
  lea rax, [rsi * 8]
  ret
.Lfive:
  mov rax, rdx
  shr rax, 2
  ret
.Ldefault:
  mov rax, -1
  ret
.size dispatch, .-dispatch

.globl _start
.type _start, @function
_start:
  ud2
.size _start, .-_start

.ifdef WRITABLE
.data
.else
.section .rodata
.endif
.p2align 3
.Ltable:
  .quad .Lzero, .Lone, .Ltwo, .Lthree, .Lfour, .Lfive

.section .note.GNU-stack,"",@progbits
