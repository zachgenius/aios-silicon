# IDs[4], costs[4], cap, then two fallback vectors of four FP32 words.
# Emit each attempted pair in order, then 16 only on exhaustion.
.limits 17 4096 1 13 2
fits r20 0
jz r20 fallbackA
score r0 0 0
jump second
fallbackA:
li r20 9
input r0 r20
li r20 10
input r1 r20
li r20 11
input r2 r20
li r20 12
input r3 r20
second:
fits r20 1
jz r20 fallbackB
score r4 1 0
jump combine
fallbackB:
li r20 13
input r4 r20
li r20 14
input r5 r20
li r20 15
input r6 r20
li r20 16
input r7 r20

# Store the twelve distinct pairs in lexicographic order.
combine:
fadd r8 r0 r5
fadd r9 r0 r6
fadd r10 r0 r7
fadd r11 r1 r4
fadd r12 r1 r6
fadd r13 r1 r7
fadd r14 r2 r4
fadd r15 r2 r5
fadd r16 r2 r7
fadd r17 r3 r4
fadd r18 r3 r5
fadd r19 r3 r6
li r20 1
li r21 3
li r22 4
li r23 8
li r24 20
input r25 r23
li r26 12
li r27 0
# r0,r1 hold the score and register number of the last rejected pair.
again:
li r2 0
mov r3 r23
scan:
get r4 r3
jz r27 eligible
fgt r5 r4 r0
jz r5 lower
jump advance
lower:
fgt r5 r0 r4
jz r5 tied
jump eligible
tied:
gt r5 r3 r1
jz r5 advance
eligible:
jz r2 win
fgt r5 r4 r6
jz r5 advance
win:
mov r2 r3
mov r6 r4
advance:
add r3 r3 r20
eq r5 r3 r24
jz r5 scan

# Expand the compact index into a row and a non-diagonal column.
sub r7 r2 r23
li r28 0
row:
gt r5 r21 r7
jz r5 nextrow
gt r5 r28 r7
jz r5 skipdiag
jump attempt
nextrow:
sub r7 r7 r21
add r28 r28 r20
jump row
skipdiag:
add r7 r7 r20
attempt:
mul r29 r28 r22
add r29 r29 r7
emit r29
fork retry
# Subtract only after checking the first cost. Avoid uint32 wrap.
add r28 r28 r22
input r28 r28
gt r5 r28 r25
jz r5 remaining
back
remaining:
sub r25 r25 r28
add r7 r7 r22
input r7 r7
gt r5 r7 r25
jz r5 accepted
back
accepted:
halt
retry:
mov r0 r6
mov r1 r2
add r27 r27 r20
eq r5 r27 r26
jz r5 again
li r29 16
emit r29
halt
