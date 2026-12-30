"""E366. Frozen before opening the new evaluation trajectories."""
# (number of contiguous low IDs, include the entire committed history).
# Zero denotes the unmodified full vocabulary.
MODES = [(4096,True),(16384,False),(16384,True),(65536,True),(131072,True),(0,False)]
PRIMARY = (65536,True)
FRESH = [
    ("physics","Why does a bicycle stay upright when it moves quickly?"),
    ("memo","The committee decided to postpone the vote until"),
    ("recipe","To make a simple vinaigrette, whisk together"),
    ("algebra","If twice a number plus seven equals twenty-three, what is the number?"),
    ("java","public static int sum(int[] values) {\n    int total = 0;\n    "),
    ("japanese","雨が止んだので、子供たちは公園へ"),
    ("spanish","El equipo de investigación anunció que había descubierto"),
    ("logic","All ravens are birds. Some birds cannot fly. Does it follow that some ravens cannot fly?"),
]
