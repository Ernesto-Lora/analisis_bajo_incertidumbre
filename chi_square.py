from scipy.stats import chi2

def conditional_independence_test(T, df, alpha=0.05):
    """
    Hypothesis test for conditional independence using chi-square.
    
    Parameters:
        T (float): Test statistic T = 2NI
        df (int): Degrees of freedom
        alpha (float): Significance level (default 0.05)
    
    Returns:
        dict: results with p-value, critical value, decision
    """
    # p-value = P(Chi2 >= T)
    p_value = 1 - chi2.cdf(T, df)
    
    # critical chi-square value
    critical_value = chi2.ppf(1 - alpha, df)
    
    # reject if T exceeds critical value
    reject = T > critical_value
    
    return {
        "T": T,
        "df": df,
        "alpha": alpha,
        "critical_value": critical_value,
        "p_value": p_value,
        "reject_null": reject
    }

T = 2.18716   # your test statistic
df = 1*1*2     # degrees of freedom
alpha = 0.05

result = conditional_independence_test(T, df, alpha)
print(result)

