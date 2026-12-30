# args = target, five weights. Enumerate every witness, skipping first.
.limits 6 1024 5 32 0
li r0 0
input r1 r0
li r2 1
li r3 6
li r4 1
loop:
eq r5 r4 r3
jz r5 split
eq r5 r6 r1
jz r5 reject
emit r7
reject:
back
split:
add r7 r7 r7
fork take
jump next
take:
input r8 r4
add r6 r6 r8
add r7 r7 r2
next:
add r4 r4 r2
jump loop
