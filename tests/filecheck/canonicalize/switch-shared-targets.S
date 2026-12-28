#
# This file is distributed under the MIT License. See LICENSE.md for details.
#

# RUN: llvm-mc -triple=x86_64-pc-linux-gnu -filetype=obj %s -o %t.o
# RUN: ld.lld -e _start %t.o -o %t
# RUN: %root/bin/revng quick artifact emit-tagless-c-as-single-file %t | FileCheck %s --implicit-check-not='switch (*'

# Eight bounded inputs produce seven targets: the two holes in the signed
# range share the default target. Every original target must stay reachable.
# Cases that share the default target can be omitted from the switch.
# CHECK-LABEL: signed_range(
# CHECK: {{.*}} = 99;
# CHECK: switch ((generic32_t) argument_0) {
# CHECK: case 0U:
# CHECK-NEXT: {{.*}} = 103;
# CHECK: case 1U:
# CHECK-NEXT: {{.*}} = 104;
# CHECK: case 3U:
# CHECK-NEXT: {{.*}} = 106;
# CHECK: case 4U:
# CHECK-NEXT: {{.*}} = 107;
# CHECK: case 4294967293U:
# CHECK-NEXT: {{.*}} = 100;
# CHECK: case 4294967294U:
# CHECK-NEXT: {{.*}} = 101;
# CHECK: default: {
# CHECK-NEXT: } break;

# Halving the checked input produces four targets from eight input values.
# CHECK-LABEL: shr_after_check(
# CHECK: {{.*}} = 200;
# CHECK: switch ((generic32_t) argument_0) {
# CHECK: case 0U:
# CHECK-NEXT: case 1U: {
# CHECK-NEXT: } break;
# CHECK: case 2U:
# CHECK-NEXT: case 3U:
# CHECK-NEXT: {{.*}} = 201;
# CHECK: case 4U:
# CHECK-NEXT: case 5U:
# CHECK-NEXT: {{.*}} = 202;
# CHECK: case 6U:
# CHECK-NEXT: case 7U:
# CHECK-NEXT: {{.*}} = 203;
# CHECK-LABEL: _start(

.intel_syntax noprefix
.text
.globl signed_range
.type signed_range, @function
signed_range:
  add edi, 3
  cmp edi, 7
  ja .Ldefault
  jmp qword ptr [.Lsigned_table + rdi * 8]
.Ls0:
  mov eax, 100
  ret
.Ls1:
  mov eax, 101
  ret
.Ls3:
  mov eax, 103
  ret
.Ls4:
  mov eax, 104
  ret
.Ls6:
  mov eax, 106
  ret
.Ls7:
  mov eax, 107
  ret
.Ldefault:
  mov eax, 99
  ret
.size signed_range, .-signed_range

.globl shr_after_check
.type shr_after_check, @function
shr_after_check:
  cmp edi, 7
  ja .Lout
  shr edi, 1
  jmp qword ptr [.Lhalved_table + rdi * 8]
.Lh0:
  mov eax, 200
  ret
.Lh1:
  mov eax, 201
  ret
.Lh2:
  mov eax, 202
  ret
.Lh3:
  mov eax, 203
  ret
.Lout:
  mov rax, -1
  ret
.size shr_after_check, .-shr_after_check

.globl _start
.type _start, @function
_start:
  ud2
.size _start, .-_start

.section .rodata
.p2align 3
.Lsigned_table:
  .quad .Ls0, .Ls1, .Ldefault, .Ls3, .Ls4, .Ldefault, .Ls6, .Ls7
.Lhalved_table:
  .quad .Lh0, .Lh1, .Lh2, .Lh3
.section .note.GNU-stack,"",@progbits
