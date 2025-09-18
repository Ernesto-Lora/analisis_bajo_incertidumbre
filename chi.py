import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2

# x-axis range
x = np.linspace(0, 20, 1000)

# Different degrees of freedom
dfs = [1, 2, 5, 10, 20]

plt.figure(figsize=(10, 6))

for df in dfs:
    plt.plot(x, chi2.pdf(x, df), label=f'df={df}')

plt.title("Chi-Square Distribution for Different Degrees of Freedom")
plt.xlabel("x")
plt.ylabel("Probability Density")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.show()
