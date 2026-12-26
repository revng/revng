#
# This file is distributed under the MIT License. See LICENSE.md for details.
#

# RUN: llvm-mc -triple=x86_64-pc-linux-gnu -filetype=obj %s -o %t.o
# RUN: ld.lld -e _start %t.o -o %t
# RUN: %root/bin/revng quick artifact emit-tagless-c-as-single-file %t | FileCheck %s --implicit-check-not='case ' --implicit-check-not='switch ('

# A guard-only mask must expose bounds on the unmasked index. A mask shared
# with the index must remain the selector: don't expand its cases into every
# possible unmasked input. Also cover masks with too many bits to enumerate.

# CHECK-LABEL: guard_only(
# CHECK: switch ((generic32_t) argument_0) {
# CHECK: case 0U:
# CHECK: case 1U:
# CHECK-NEXT: {{.*}} = 101;
# CHECK: case 2U:
# CHECK-NEXT: {{.*}} = 0x66;
# CHECK: case 3U:
# CHECK-NEXT: {{.*}} = 103;
# CHECK: case 4U:
# CHECK-NEXT: {{.*}} = 104;
# CHECK: case 5U:
# CHECK-NEXT: {{.*}} = 105;
# CHECK: case 6U:
# CHECK-NEXT: {{.*}} = 106;
# CHECK: case 7U:
# CHECK-NEXT: {{.*}} = 107;

# CHECK-LABEL: masked_index(
# CHECK: switch ((generic32_t) argument_0 & -4U) {
# CHECK: case 0U:
# CHECK-NEXT: {{.*}} = 100;
# CHECK: case 4U:
# CHECK-NEXT: {{.*}} = 101;
# CHECK: case 8U:
# CHECK-NEXT: {{.*}} = 0x66;
# CHECK: case 12U:
# CHECK-NEXT: {{.*}} = 103;
# CHECK: case 16U:
# CHECK-NEXT: {{.*}} = 104;

# CHECK-LABEL: large_masked_index(
# CHECK: switch ((generic32_t) argument_0 & -0x1000U) {
# CHECK: case 0x0U:
# CHECK-NEXT: {{.*}} = 100;
# CHECK: case 0x1000U:
# CHECK-NEXT: {{.*}} = 101;
# CHECK: case 0x2000U:
# CHECK-NEXT: {{.*}} = 0x66;
# CHECK: case 0x3000U:
# CHECK-NEXT: {{.*}} = 103;
# CHECK: case 0x4000U:
# CHECK-NEXT: {{.*}} = 104;
# CHECK: case 0x5000U:
# CHECK-NEXT: {{.*}} = 105;

# CHECK-LABEL: _start(

.intel_syntax noprefix
.text
.globl guard_only
.type guard_only, @function
guard_only:
  mov eax, edi
  and eax, -4
  cmp eax, 5
  ja .Lguard_only_out
  mov eax, edi
  jmp qword ptr [.Lguard_only_table + rax*8]
.Lguard_only_0:
  mov eax, 100
  ret
.Lguard_only_1:
  mov eax, 101
  ret
.Lguard_only_2:
  mov eax, 102
  ret
.Lguard_only_3:
  mov eax, 103
  ret
.Lguard_only_4:
  mov eax, 104
  ret
.Lguard_only_5:
  mov eax, 105
  ret
.Lguard_only_6:
  mov eax, 106
  ret
.Lguard_only_7:
  mov eax, 107
  ret
.Lguard_only_out:
  mov rax, -1
  ret
.size guard_only, .-guard_only

.globl masked_index
.type masked_index, @function
masked_index:
  and edi, -4
  cmp edi, 17
  ja .Lmasked_index_out
  jmp qword ptr [.Lmasked_index_table + rdi*2]
.Lmasked_index_0:
  mov eax, 100
  ret
.Lmasked_index_1:
  mov eax, 101
  ret
.Lmasked_index_2:
  mov eax, 102
  ret
.Lmasked_index_3:
  mov eax, 103
  ret
.Lmasked_index_4:
  mov eax, 104
  ret
.Lmasked_index_out:
  mov rax, -1
  ret
.size masked_index, .-masked_index

.globl large_masked_index
.type large_masked_index, @function
large_masked_index:
  and edi, -4096
  cmp edi, 20480
  ja .Llarge_masked_index_out
  shr edi, 12
  jmp qword ptr [.Llarge_masked_index_table + rdi*8]
.Llarge_masked_index_0:
  mov eax, 100
  ret
.Llarge_masked_index_1:
  mov eax, 101
  ret
.Llarge_masked_index_2:
  mov eax, 102
  ret
.Llarge_masked_index_3:
  mov eax, 103
  ret
.Llarge_masked_index_4:
  mov eax, 104
  ret
.Llarge_masked_index_5:
  mov eax, 105
  ret
.Llarge_masked_index_out:
  mov rax, -1
  ret
.size large_masked_index, .-large_masked_index

.globl _start
.type _start, @function
_start:
  ud2
.size _start, .-_start

.section .rodata
.p2align 3
.Lguard_only_table:
  .quad .Lguard_only_0, .Lguard_only_1, .Lguard_only_2, .Lguard_only_3, .Lguard_only_4, .Lguard_only_5, .Lguard_only_6, .Lguard_only_7
.Lmasked_index_table:
  .quad .Lmasked_index_0, .Lmasked_index_1, .Lmasked_index_2, .Lmasked_index_3, .Lmasked_index_4
.Llarge_masked_index_table:
  .quad .Llarge_masked_index_0, .Llarge_masked_index_1, .Llarge_masked_index_2, .Llarge_masked_index_3, .Llarge_masked_index_4, .Llarge_masked_index_5
.section .note.GNU-stack,"",@progbits
