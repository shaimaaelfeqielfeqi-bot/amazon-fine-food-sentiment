# Locked. Import it, do not edit it.
import re

import pandas as pd

TAG_RE = re.compile(r'<[^>]+>')
SPACE_RE = re.compile(r'\s+')

SPLIT_PATH = '/content/drive/MyDrive/NLP-Project/split.csv'


def clean(text):
    text = TAG_RE.sub(' ', str(text))
    text = text.replace('\n', ' ').replace('\r', ' ')
    text = SPACE_RE.sub(' ', text)
    return text.strip().lower()


def load_split(path=SPLIT_PATH):
    split = pd.read_csv(path)
    train = split[split['split'] == 'train'].copy()
    val = split[split['split'] == 'val'].copy()
    test = split[split['split'] == 'test'].copy()
    return train, val, test
