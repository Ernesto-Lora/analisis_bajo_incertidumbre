import pandas as pd
import numpy as np

# ---------- Load data ----------
df = pd.read_csv("data.csv")  # expect columns: a, b, c
N = len(df)

# ---------- Step 1: Marginal P(b) (fraction + decimal) ----------
print("=== Step 1: Marginal Probability of b ===")
counts_b = df['b'].value_counts().sort_index()
p_b = {}  # decimal probs
for val in counts_b.index:
    frac = f"{counts_b[val]}/{N}"
    prob = counts_b[val] / N
    p_b[val] = prob
    print(f"P(b={val}) = {frac} = {prob}")

# ---------- Step 2: Conditional P(a|b) (fraction + decimal) ----------
print("\n=== Step 2: Conditional Probability P(a|b) ===")
counts_ab = df.groupby('b')['a'].value_counts().unstack().fillna(0).astype(int)
p_a_given_b = {}
for b_val in counts_ab.index:
    total_b = counts_ab.loc[b_val].sum()
    p_a_given_b[b_val] = {}
    for a_val in counts_ab.columns:
        cnt = counts_ab.loc[b_val, a_val]
        frac = f"{cnt}/{total_b}" if total_b > 0 else f"0/0"
        prob = cnt / total_b if total_b > 0 else 0.0
        p_a_given_b[b_val][a_val] = prob
        print(f"P(a={a_val}|b={b_val}) = {frac} = {prob}")

# ---------- Step 3: Conditional P(c|b) (fraction + decimal) ----------
print("\n=== Step 3: Conditional Probability P(c|b) ===")
counts_cb = df.groupby('b')['c'].value_counts().unstack().fillna(0).astype(int)
p_c_given_b = {}
for b_val in counts_cb.index:
    total_b = counts_cb.loc[b_val].sum()
    p_c_given_b[b_val] = {}
    for c_val in counts_cb.columns:
        cnt = counts_cb.loc[b_val, c_val]
        frac = f"{cnt}/{total_b}" if total_b > 0 else f"0/0"
        prob = cnt / total_b if total_b > 0 else 0.0
        p_c_given_b[b_val][c_val] = prob
        print(f"P(c={c_val}|b={b_val}) = {frac} = {prob}")

# ---------- Step 4: Joint P(a,b,c) via product of decimals (printed as decimals product) ----------
print("\n=== Step 4: Joint Probability P(a,b,c) = P(b) * P(a|b) * P(c|b) ===")
# Ensure we iterate over the union of possible values
for b_val in sorted(p_b.keys()):
    # use the keys from conditional dictionaries (they may include different labels)
    a_vals = sorted(p_a_given_b.get(b_val, {}).keys())
    c_vals = sorted(p_c_given_b.get(b_val, {}).keys())
    for a_val in a_vals:
        for c_val in c_vals:
            pb = p_b[b_val]
            pab = p_a_given_b[b_val].get(a_val, 0.0)
            pcb = p_c_given_b[b_val].get(c_val, 0.0)
            prob = pb * pab * pcb
            # print decimals multiplied (no fractions)
            print(f"P(a={a_val}, b={b_val}, c={c_val}) = {pb} * {pab} * {pcb} = {prob}")

# ---------- Step 5: Conditional Mutual Information I(A;B|C) ----------
# Do not print the process — only print final numeric value.
# We'll compute:
# I(A;B|C) = sum_{a,b,c} p(a,b,c) * log2( p(a,c|b) / ( p(a|b) * p(c|b) ) )
# Use empirical counts:
#   p(a,b,c) = count(a,b,c) / N
#   p(a,c|b) = count(a,c,b) / count(b)
#   p(a|b)   = count(a,b) / count(b)
#   p(c|b)   = count(c,b) / count(b)
#
# Skip any term where p(a,b,c) == 0 or denominator probabilities are zero.

# compute counts for all combos
counts_abc = df.groupby(['a', 'b', 'c']).size().rename("count").reset_index()
# prepare helper lookups
counts_ab_pairs = df.groupby(['a', 'b']).size().rename("count_ab")
counts_cb_pairs = df.groupby(['c', 'b']).size().rename("count_cb")
counts_acb = df.groupby(['a', 'c', 'b']).size().rename("count_acb")  # same as abc with different order
counts_b_lookup = counts_b  # series: index=b_val -> count

I_val = 0.0
for row in counts_abc.itertuples(index=False):
    a_val, b_val, c_val, cnt_abc = row
    p_abc = cnt_abc / N
    if p_abc == 0:
        continue

    # count(b)
    cnt_b = counts_b_lookup.get(b_val, 0)
    if cnt_b == 0:
        continue

    # p(a,c|b) = count(a,c,b) / count(b)
    cnt_acb = counts_acb.get((a_val, c_val, b_val), 0)
    if cnt_acb == 0:
        continue
    p_ac_given_b = cnt_acb / cnt_b

    # p(a|b)
    cnt_ab = counts_ab_pairs.get((a_val, b_val), 0)
    if cnt_ab == 0:
        continue
    p_a_given_b_emp = cnt_ab / cnt_b

    # p(c|b)
    cnt_cb = counts_cb_pairs.get((c_val, b_val), 0)
    if cnt_cb == 0:
        continue
    p_c_given_b_emp = cnt_cb / cnt_b

    denom = p_a_given_b_emp * p_c_given_b_emp
    if denom == 0:
        continue

    ratio = p_ac_given_b / denom
    if ratio <= 0:
        continue

    I_val += p_abc * np.log2(ratio)

# Print final CMI (single line)
print("\n=== Final Result ===")
print(f"I(a; b | c) = {I_val}")
