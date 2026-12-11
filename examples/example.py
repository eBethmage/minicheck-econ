"""Score examples/pairs.csv with any Python 3.8+:  python3 examples/example.py"""
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "python"))
import minicheck_local as mc

for row in mc.score_csv(os.path.join(here, "pairs.csv")):
    print(f"{row['probability']:.3f}  {row['expected']:<13}  {row['claim']}")
