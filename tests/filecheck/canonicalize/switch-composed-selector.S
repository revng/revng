#
# This file is distributed under the MIT License. See LICENSE.md for details.
#

# RUN: llvm-mc -triple=x86_64-pc-linux-gnu -filetype=obj %s -o %t.o
# RUN: ld.lld -e _start %t.o -o %t
# RUN: %root/bin/revng quick artifact emit-tagless-c-as-single-file %t | FileCheck %s --implicit-check-not='switch (*'

# The checked input alone does not determine the target: flag can select
# index 1. Keep that choice in the new selector and the original x <= 3 guard.
# The scaled selector's exact values are {0, 8, 16, 24}, not all of [0, 24].
# CHECK-LABEL: check_other_reg(
# CHECK: argument_0
# CHECK: switch ({{.*}}argument_1{{.*}}argument_0{{.*}}) {
# CHECK: case 0U:
# CHECK: case 8U:
# CHECK-NEXT: {{.*}} = 101;
# CHECK: case 16U:
# CHECK-NEXT: {{.*}} = 0x66;
# CHECK: case 24U:
# CHECK-NEXT: {{.*}} = 103;

# Generalize to two independently bounded inputs, not just selects.
# CHECK-LABEL: sum_indices(
# CHECK: switch ({{.*}}argument_0{{.*}}argument_1{{.*}}) {
# CHECK: case 0U:
# CHECK: case 1U:
# CHECK: case 2U:
# CHECK: case 3U:
# CHECK: case 4U:
# CHECK: case 5U:
# CHECK: case 6U:
# CHECK-LABEL: _start(

.intel_syntax noprefix
.text
.globl check_other_reg
.type check_other_reg, @function
check_other_reg:
  mov ecx, edi
  test esi, esi
  jz .Lcheck
  mov ecx, 1
.Lcheck:
  cmp edi, 3
  ja .Lout
  jmp qword ptr [.Ltable + rcx * 8]
.Lzero:
  mov eax, 100
  ret
.Lone:
  mov eax, 101
  ret
.Ltwo:
  mov eax, 102
  ret
.Lthree:
  mov eax, 103
  ret
.Lout:
  mov rax, -1
  ret
.size check_other_reg, .-check_other_reg

.globl sum_indices
.type sum_indices, @function
sum_indices:
  cmp edi, 3
  ja .Lsum_out
  cmp esi, 3
  ja .Lsum_out
  mov edi, edi
  mov esi, esi
  add rdi, rsi
  jmp qword ptr [.Lsum_table + rdi * 8]
.Lsum0:
  mov eax, 200
  ret
.Lsum1:
  mov eax, 201
  ret
.Lsum2:
  mov eax, 202
  ret
.Lsum3:
  mov eax, 203
  ret
.Lsum4:
  mov eax, 204
  ret
.Lsum5:
  mov eax, 205
  ret
.Lsum6:
  mov eax, 206
  ret
.Lsum_out:
  mov rax, -1
  ret
.size sum_indices, .-sum_indices

.globl _start
.type _start, @function
_start:
  ud2
.size _start, .-_start

.section .rodata
.p2align 3
.Ltable:
  .quad .Lzero, .Lone, .Ltwo, .Lthree
.Lsum_table:
  .quad .Lsum0, .Lsum1, .Lsum2, .Lsum3, .Lsum4, .Lsum5, .Lsum6
.section .note.GNU-stack,"",@progbits
