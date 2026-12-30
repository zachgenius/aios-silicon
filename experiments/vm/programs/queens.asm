# Four rows, each input 0 (free) or 1..4 (pinned column).
# r0 = row, r1 = proposed column, r6 = decimal prefix.
# r16..r19 hold the columns of accepted rows.
.limits 4 4096 4 2 0
li r2 1
li r3 4
li r4 10
li r5 16
row:
input r7 r0
mov r1 r2
try:
fork advance
jz r7 check
eq r12 r1 r7
jz r12 reject
check:
li r8 0
scan:
eq r12 r8 r0
jz r12 conflict
# Commit this column to its row. Indexed reads use get.
li r12 0
eq r13 r0 r12
jz r13 one
mov r16 r1
jump place
one:
eq r13 r0 r2
jz r13 two
mov r17 r1
jump place
two:
li r12 2
eq r13 r0 r12
jz r13 three
mov r18 r1
jump place
three:
mov r19 r1
place:
mul r6 r6 r4
add r6 r6 r1
add r0 r0 r2
eq r12 r0 r3
jz r12 row
emit r6
reject:
back
advance:
add r1 r1 r2
gt r12 r1 r3
jz r12 try
back
conflict:
add r9 r5 r8
get r9 r9
eq r12 r1 r9
jz r12 diagonals
back
diagonals:
sub r10 r0 r8
add r11 r9 r10
eq r12 r11 r1
jz r12 other
back
other:
add r11 r1 r10
eq r12 r11 r9
jz r12 continue
back
continue:
add r8 r8 r2
jump scan
