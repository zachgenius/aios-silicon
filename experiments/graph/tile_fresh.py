"""Fresh tile prompts against an uncached upstream forward, through position 64."""
from hybrid_holdout import main
from tile_link import image


def validate(widths=(2,4),stage="candidate"):
    prompts = (
        "def running_totals(values):\n    \"\"\"Return the cumulative sum after each element, starting at zero.\"\"\"\n    ",
        "A baker made 24 rolls. She sold half of them in the morning and gave three to her neighbors. How many rolls does she have left?",
        "星期六上午，两个小朋友一起骑自行车去公园。路过一座石桥时，他们发现了",
    )
    for width in widths:
        print("width",width)
        main(image(width,stage)/"generate",prompts)


if __name__=="__main__":
    validate()
