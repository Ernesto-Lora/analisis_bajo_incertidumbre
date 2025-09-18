import pandas as pd

# Load CSV (must contain columns: a, b, c)
df = pd.read_csv("data.csv")

N = len(df)

print("=== Step 1: Marginal Probability of b ===")
counts_b = df['b'].value_counts().sort_index()
p_b = {}
for val in counts_b.index:
    frac = f"{counts_b[val]}/{N}"
    prob = counts_b[val] / N
    p_b[val] = prob
    print(f"P(b={val}) = {frac} = {prob}")

print("\n=== Step 2: Conditional Probability P(a|b) ===")
counts_ab = df.groupby('b')['a'].value_counts().unstack().fillna(0).astype(int)
p_a_given_b = {}
for b_val in counts_ab.index:
    total_b = counts_ab.loc[b_val].sum()
    p_a_given_b[b_val] = {}
    for a_val in counts_ab.columns:
        frac = f"{counts_ab.loc[b_val, a_val]}/{total_b}"
        prob = counts_ab.loc[b_val, a_val] / total_b if total_b > 0 else 0
        p_a_given_b[b_val][a_val] = prob
        print(f"P(a={a_val}|b={b_val}) = {frac} = {prob}")

print("\n=== Step 3: Conditional Probability P(c|b) ===")
counts_cb = df.groupby('b')['c'].value_counts().unstack().fillna(0).astype(int)
p_c_given_b = {}
for b_val in counts_cb.index:
    total_b = counts_cb.loc[b_val].sum()
    p_c_given_b[b_val] = {}
    for c_val in counts_cb.columns:
        frac = f"{counts_cb.loc[b_val, c_val]}/{total_b}"
        prob = counts_cb.loc[b_val, c_val] / total_b if total_b > 0 else 0
        p_c_given_b[b_val][c_val] = prob
        print(f"P(c={c_val}|b={b_val}) = {frac} = {prob}")

print("\n=== Step 4: Joint Probability P(a,b,c) = P(b) * P(a|b) * P(c|b) ===")
for b_val in p_b.keys():
    for a_val in p_a_given_b[b_val].keys():
        for c_val in p_c_given_b[b_val].keys():
            pb = p_b[b_val]
            pab = p_a_given_b[b_val][a_val]
            pcb = p_c_given_b[b_val][c_val]
            prob = pb * pab * pcb
            print(f"P(a={a_val}, b={b_val}, c={c_val}) = {pb} * {pab} * {pcb} = {prob}")
