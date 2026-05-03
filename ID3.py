import pandas as pd
import numpy as np
from pprint import pprint

# Load data
df = pd.read_csv('play_tennis - play_tennis.csv')
target, features = df.columns[-1], df.columns[:-1].tolist()

def entropy(s):
    p = s.value_counts(normalize=True)
    return -np.sum(p * np.log2(p))

def id3(data, f_list, target_name):
    if len(data[target_name].unique()) == 1: return data[target_name].iloc[0]
    if not f_list: return data[target_name].mode()[0]
    
    # Calculate Information Gain using groupby
    gains = {f: entropy(data[target_name]) - sum(len(sub)/len(data) * entropy(sub[target_name]) 
             for _, sub in data.groupby(f)) for f in f_list}
    best = max(gains, key=gains.get)
    
    tree = {best: {v: id3(data[data[best]==v], [f for f in f_list if f != best], target_name) 
                   if not data[data[best]==v].empty else data[target_name].mode()[0]
                   for v in df[best].unique()}}
    return tree

def predict(tree, sample):
    res = tree[next(iter(tree))].get(sample[next(iter(tree))])
    return predict(res, sample) if isinstance(res, dict) else res

# Execute
dtree = id3(df, features, target)
print("Decision Tree Structure:"); pprint(dtree)

sample = {'Outlook': 'Sunny', 'Temperature': 'Hot', 'Humidity': 'High', 'Wind': 'Weak'}
print(f"\nSample: {sample}\nPrediction: {predict(dtree, sample)}")