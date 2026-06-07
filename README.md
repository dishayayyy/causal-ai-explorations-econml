# Causal AI Explorations — Part 3: Who Actually Responds to a Loyalty Program?

> This is Part 3 of my Causal AI Explorations series, where I work through real datasets to build intuition for causal reasoning. Each entry picks a question that correlation alone can't answer.

## → [Part 1: Does High Blood Sugar Cause Heart Disease?](https://github.com/dishayayyy/causal-ai-explorations-01-healthcare)
## → [Part 2: Is Mandatory Overtime Causally Unfair?](https://github.com/dishayayyy/causal-ai-explorations-02-hiring-fairness)

## What I Wanted to Learn

Parts 1 and 2 used DoWhy to estimate a single average treatment effect — one number summarizing the causal impact across everyone. But that average hides something important: people respond differently to the same intervention.

I wanted to understand:

- What heterogeneous treatment effects are and why they matter for decision-making
- How Double Machine Learning (DML) separates the causal effect from confounding using ML first-stage models
- Why a nonparametric method like CausalForestDML can recover sharp nonlinearities that a parametric model like LinearDML cannot
- How to move from "what is the effect" to "who should we target" using policy learning

---

## The Question

**Does joining a loyalty program increase purchase frequency — and which customers respond most strongly?**

Knowing the average effect is not enough for targeting decisions. A business enrolling customers in a loyalty program has limited resources and needs to know *who* to target. A customer who would have bought anyway provides no return on the enrollment cost. The question is who is actually moved by the intervention.

---

## What I Did

**Dataset:** Synthetic retail dataset (10,000 customers, 9 features) — structure modeled on the Kaggle "Predict Customer Purchase Behavior" dataset, with a known data generating process embedded for ground truth comparison

**Setup:**

| Variable | Column | Role |
|----------|--------|------|
| Treatment (T) | LoyaltyProgram | Binary — enrolled or not |
| Outcome (Y) | NumberOfPurchases | Purchase frequency |
| Heterogeneity (X) | AnnualIncome | Who responds differently |
| Confounders (W) | Age, Gender, TimeSpentOnWebsite, ProductCategory, DiscountsAvailed | Affect both enrollment and purchases |

**Known ground truth (DGP):**
- CATE = 8 extra purchases for low-income customers (< 50k)
- CATE = 3 extra purchases for high-income customers (>= 50k)
- Confounding: low-income customers are less likely to be enrolled (P=0.3 vs P=0.7), creating a spurious correlation

**Method:**
1. Defined variable roles and visualized the ground truth CATE function
2. Fit LinearDML with polynomial features to estimate parametric heterogeneity
3. Fit CausalForestDML to estimate nonparametric heterogeneity
4. Compared both estimates against the known ground truth
5. Used SingleTreeCateInterpreter to summarize who responds most
6. Used SingleTreePolicyInterpreter to learn a targeting rule
7. Evaluated the policy against three baselines using a cost-adjusted metric

---

## What I Found

**CATE estimation:**

| Model | Finding |
|-------|---------|
| LinearDML | Captured the right direction (decreasing effect with income) but fit a smooth quadratic curve, missing the sharp drop at 50k |
| CausalForestDML | Correctly detected the step at ~49,538 income, estimated CATE ~6.5 for low-income and ~3 for high-income customers |

**Interpretation (SingleTreeCateInterpreter):**

The tree split at AnnualIncome <= 49,538 — nearly exactly the true threshold — with CATE mean of 6.6 on the left and 2.9 on the right.

**Policy recommendation (cost = 4 per enrollment):**

| Policy | Net Value | Rank |
|--------|-----------|------|
| Our Policy (target low-income) | 14.93 | 1 |
| Enroll Everyone | 14.18 | 2 |
| Enroll No One | 14.01 | 3 |
| Status Quo | 13.76 | 4 |

---

## What Surprised Me

The LinearDML result was more informative than I expected it to be. Even though it couldn't capture the sharp step, it still got the direction right and its confidence interval was tight. It's not that LinearDML is wrong — it's that it's asking a slightly different question, fitting the best smooth approximation rather than the true nonlinear function.

The policy comparison was also instructive. "Enroll Everyone" beats our policy on raw purchases — but once you account for the cost of enrollment, targeting is strictly better. The business case for heterogeneous treatment effect estimation only becomes visible when you include costs.

---

## Tools Used

- Python, Jupyter Notebook
- EconML (LinearDML, CausalForestDML, SingleTreeCateInterpreter, SingleTreePolicyInterpreter)
- scikit-learn, pandas, numpy, matplotlib

---

## Series

This is Part 3 of Causal AI Explorations.

→ [Part 1: Does High Blood Sugar Cause Heart Disease?](https://github.com/dishayayyy/causal-ai-explorations-01-healthcare)
→ [Part 2: Is Mandatory Overtime Causally Unfair?](https://github.com/dishayayyy/causal-ai-explorations-02-hiring-fairness)
