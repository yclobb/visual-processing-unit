"""Score table of a blind test:  python score.py [test22]"""
import glob
import json
import os
import sys
from collections import defaultdict

test = sys.argv[1] if len(sys.argv) > 1 else 'test22'
here = os.path.dirname(os.path.abspath(__file__))
total = defaultdict(lambda: defaultdict(float))     # pack -> question type -> marks
count = defaultdict(int)
for path in glob.glob(os.path.join(here, test, '*.json')):
    with open(path, encoding='utf-8') as f:
        questions = json.load(f)
    for q in questions:
        for kind in ('all', q['type']):
            count[kind] += 1
            for pack, given in q['answers'].items():
                total[pack][kind] += given['mark']

kinds = ['all'] + sorted(k for k in count if k != 'all')
print(f"{test:8}" + ''.join(f'{k + "/" + str(count[k]):>11}' for k in kinds))
for pack, marks in total.items():
    print(f'{pack:8}' + ''.join(f'{marks[k]:11g}' for k in kinds))
