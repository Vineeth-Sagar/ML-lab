import pandas as pd
import numpy as np

# Load and prepare data
data = pd.read_csv('enjoysport - enjoysport.csv')
concepts, target = np.array(data.iloc[:, :-1]), data.iloc[:, -1]

s = concepts[0].copy()
g = [['?' for _ in range(len(s))] for _ in range(len(s))]

for i, (h, t) in enumerate(zip(concepts, target)):
    if t == "Yes":
        for x in range(len(s)):
            if h[x] != s[x]:
                s[x] = '?'
                for hyp in g: hyp[x] = '?' # Generalize G to match S
    else:
        for x in range(len(s)):
            # Specialize G only where it differs from S and matches the negative instance
            g[x][x] = s[x] if h[x] != s[x] and s[x] != '?' else '?'

    # Row-wise display
    cg = [gh for gh in g if any(v != '?' for v in gh)]
    print(f"Row {i+1} ({t}): {list(h)}\nS{i+1}: {list(s)}\nG{i+1}: {cg if cg else [['?' for _ in range(len(s))]]}\n")

print("-" * 20 + f"\nFINAL S: {list(s)}\nFINAL G: {[gh for gh in g if any(v != '?' for v in gh)]}")