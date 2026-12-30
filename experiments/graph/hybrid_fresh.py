"""Cold, uncached comparison on new prompts after timing."""
from hybrid_holdout import main
from hybrid_validate import FAST


if __name__=="__main__":
    main(FAST,(
        "def merge_sorted(left, right):\n    \"\"\"Merge two sorted lists into one sorted list without changing either input.\"\"\"\n    ",
        "A farmer has twelve sheep in one field and nine sheep in another. Three sheep move from the first field to the second. How many sheep are in each field now? Explain your answer.",
        "夏天的午后，小朋友们在图书馆里读书。突然，窗外传来了一阵特别的声音，大家都抬起了头。",
    ))
