"""E572. Choose a draft on the first four prompts and freeze it before validation."""
from pathlib import Path
import sys

SCREEN=[
    'A compass needle points north because',
    'If twelve machines make 84 parts per hour, one machine makes',
    'def longest_word(sentence):\n    words = sentence.split()\n',
    'At the bottom of her backpack, Elena discovered',
]
HELD=[
    'An astronaut on the Moon can jump higher than on Earth because',
    'A shop reduces a $90 jacket by 20 percent. The new price is',
    'def read_first_line(path):\n    with open(path, "r") as stream:\n',
    'The lighthouse keeper noticed a second light moving across the bay. He',
    'What is the main difference between a compiler and an interpreter?',
    'When a bicycle turns sharply on wet pavement, the rider should',
    'Write the missing step in this calculation: 8 times 17 equals 8 times 10 plus',
    'A jar holds five black stones and two white stones. The probability of drawing a white stone is',
]


REUSE=[
    'Why is a metal spoon colder to the touch than a wooden spoon at the same temperature?',
    'A library has 18 shelves with 25 books each. After lending 47 books, it has',
    'def keep_even_numbers(values):\n    """Return a new list containing only even numbers."""\n',
    'The cat had disappeared just before the visitors arrived. A faint sound came from',
    'In a binary search tree, the left child of a node contains',
    'Give three practical ways to reduce food waste at home. The first is',
    'To convert 2.5 hours into minutes, multiply',
    'Explain how to tell whether an integer is divisible by nine.',
]


FINAL=[
    'At high altitude, water boils at a lower temperature because',
    'A cyclist rides 14 kilometers east and then 9 kilometers west. Her displacement is',
    'def clamp(value, lower, upper):\n    """Keep the value inside the inclusive interval."""\n',
    'The museum guard was about to lock the doors when he heard',
    'In computer networking, a router differs from a switch in that',
    'Describe a simple experiment that shows plants need sunlight to grow.',
    'A hexagon has six sides. To find the sum of its interior angles,',
    'What are two reasons a loaf of bread might fail to rise?',
]


if __name__=='__main__':
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(Path(sys.argv[1])))
    groups=((REUSE,24),) if sys.argv[2:]==['--reuse'] else ((SCREEN,16),(HELD,24))
    if sys.argv[2:]==['--final']:
        groups=((FINAL,24),)
    for prompts,limit in groups:
        for text in prompts:
            ids=tokenizer.encode(text,add_special_tokens=False).ids
            print(len(ids),limit,4294967295,*ids)
