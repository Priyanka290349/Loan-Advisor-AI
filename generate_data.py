import numpy as np, pandas as pd, os

rng = np.random.default_rng(42)
n = 4269

income = rng.integers(200_000, 9_900_000, n)
df = pd.DataFrame({
    "no_of_dependents": rng.integers(0, 6, n),
    "education": rng.choice(["Graduate", "Not Graduate"], n),
    "self_employed": rng.choice(["Yes", "No"], n),
    "income_annum": income,
    "loan_amount": np.clip(income * rng.uniform(0.5, 4.5, n), 300_000, 39_500_000).astype(int),
    "loan_term": rng.integers(2, 21, n),
    "cibil_score": rng.integers(300, 900, n),
    "residential_assets_value": rng.integers(0, 29_000_000, n),
    "commercial_assets_value": rng.integers(0, 19_000_000, n),
    "luxury_assets_value": rng.integers(300_000, 39_000_000, n),
    "bank_asset_value": rng.integers(0, 14_000_000, n),
})

# Approval rule: credit score matters most, then loan size vs income, then assets, plus noise
score = ((df.cibil_score - 550) / 100
         - 0.35 * (df.loan_amount / df.income_annum)
         + 2e-8 * (df.residential_assets_value + df.bank_asset_value)
         + rng.normal(0, 0.5, n))
df["loan_status"] = np.where(score > 0, "Approved", "Rejected")

os.makedirs("data", exist_ok=True)
df.to_csv("data/loan_data.csv", index=False)
print(df.shape)
print(df["loan_status"].value_counts())