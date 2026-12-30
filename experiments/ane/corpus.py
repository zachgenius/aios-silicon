"""Fixed raw prompt splits. The test cases are handwritten and never used for fitting."""
from pathlib import Path
from hashlib import sha256
from tokenizers import Tokenizer

CAL="""Why do shadows grow longer late in the day?
The longest river flowing through Egypt is
Explain the difference between a metaphor and a simile.
Finish this note to the organizer. Unfortunately I will not be able to
How many minutes are in three and a half hours?
The kitchen clock had been silent for a year. Then, one evening,
Write a small function to add the elements of an array.
How would you explain a dictionary in Python?
The gardener planted nine rows of thirteen tulips. How many bulbs did she plant?
What happens when vinegar is added to baking soda?
On a walk through the marsh I noticed
Describe the difference between listening and hearing.
If all the tickets are numbered from 21 to 44 inclusive, how many tickets are there?
What is the simplest way to make a list of tasks for a team?
A cup sits inside a bowl and the bowl is inside a bag. Where is the cup?
请介绍一下春天的特点。
¿Cómo se dice buenos días en francés?
The clock struck six as the painter
Give me three ideas for a gift made from recycled wood.
Complete the sequence of odd numbers starting at 11:
What is a common use of a spreadsheet?
If I travel at 60 miles per hour for 90 minutes, my distance is
Why does the sound of thunder reach us after the flash?
Write a paragraph about the benefits of reading fiction.""".splitlines()

def teachers():
    subjects=["gravity","cell division","the printing press","a bicycle pump","a steam engine",
              "a rain gauge","an electric motor","a sundial","a computer network","a volcano",
              "a glacier","a solar panel","the water cycle","a microscope","a telescope","a mirror"]
    tasks=["reverse a string","compute an average","merge two arrays","test for a prime number",
           "read a CSV file","sort a list of names","convert Celsius to Fahrenheit","parse a date",
           "find the maximum value","count occurrences of a word","split a sentence","check a palindrome",
           "compare two strings","calculate a distance","print a calendar","compute a running sum"]
    people=["pilot","tailor","sailor","teacher","potter","actor","doctor","farmer","child","student",
            "chef","engineer","carpenter","coach","writer","pianist"]
    places=["park","bridge","castle","mill","library","garden","hotel","factory","school","field",
            "farm","island","meadow","garage","workshop","market"]
    for i,(s,t,p,l) in enumerate(zip(subjects,tasks,people,places)):
        yield f"Explain how {s} works in simple terms."
        yield f"Write a Python program to {t}."
        yield f"Once upon a time there was a {p} who lived near a {l}."
        yield f"Give three reasons why a {p} might visit a {l}."
        yield f"A shop sold {i+12} books on Monday and {i*3+8} on Tuesday. How many books did it sell in total?"
        yield f"What is {i*5+13} multiplied by {i+3}? Show your work."
        yield f"The {p} opened the door of the {l} and saw"
        yield f"Write a short email asking a {p} about an upcoming event."

def cases():
    panel=[]
    for text in Path(__file__).with_name("unseen.txt").read_text().splitlines():
        if text.startswith("["):category=text[1:-1]
        else:panel.append((category,text))
    return panel

def splits():
    tok=Tokenizer.from_file("models/qwen3/tokenizer.json")
    groups=[list(teachers()),CAL,[s for _,s in cases()]]
    ids=[[tok.encode(s).ids for s in group] for group in groups]
    if list(map(len,ids))!=[128,24,96] or len({tuple(s) for g in ids for s in g})!=248:
        raise ValueError("prompt split")
    for name,g in zip(("train","cal","test"),ids):
        print(name,len(g),"length",min(map(len,g)),max(map(len,g)),sha256(repr(g).encode()).hexdigest())
    return ids
