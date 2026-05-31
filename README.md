\# Credit Risk Model for Bati Bank



\## Project Overview

Building an end-to-end credit scoring system for Bati Bank's buy-now-pay-later service using transaction data from an eCommerce partner. This project transforms customer behavioral data into a predictive credit risk signal, then deploys the model as a containerized REST API.



\---



\## Credit Scoring Business Understanding



\### Question 1: How does the Basel II Accord's emphasis on risk measurement influence the need for an interpretable and well-documented model?



The Basel II Accord requires financial institutions to have robust risk measurement frameworks that are transparent, auditable, and explainable. This directly impacts credit scoring models in three key ways.



First, interpretability means the bank must be able to explain WHY a particular customer received a specific credit score or loan denial. A "black box" model that cannot explain its decisions would violate Basel II principles because regulators need to verify that the model isn't discriminatory or flawed. Simple models like Logistic Regression with Weight of Evidence (WoE) transformations allow risk officers to say "this customer was flagged as high-risk because they had low transaction frequency and high recency."



Second, documentation is mandatory under Basel II. Every modeling decision must be recorded - why certain features were selected, why a particular algorithm was chosen, how missing values were handled, and what assumptions were made. This documentation protects the bank during regulatory audits and legal challenges. If a customer sues over a denied loan, the bank must produce documentation justifying that decision.



Third, Basel II's emphasis on risk measurement forces banks to continuously validate and monitor their models. Models must be retested periodically to ensure they haven't degraded in performance. Interpretable models make this validation easier because risk analysts can spot when a feature's predictive power has changed over time.



\### Question 2: Without a direct "default" label, why is a proxy variable necessary, and what business risks does proxy-based prediction introduce?



A proxy variable is necessary because the raw transaction data contains no historical information about which customers actually defaulted on loans. In supervised machine learning, we need a target variable (the "Y" or label) to train the model. Without a default label, we cannot directly predict default risk. Therefore, we must engineer a proxy - an observable behavior that we believe correlates with credit risk.



For this project, we will use RFM (Recency, Frequency, Monetary) analysis to create our proxy. Customers who shop rarely (low frequency), spend little (low monetary value), and haven't purchased recently (high recency) are labeled as "high-risk." The logic is that disengaged customers are more likely to default on buy-now-pay-later payments because they have less established spending habits and potentially lower financial stability.



However, proxy-based prediction introduces several business risks:



1\. \*\*Misclassification Risk:\*\* We might label a financially stable customer as high-risk simply because they shop infrequently. This leads to false positives - denying credit to good customers, losing business to competitors.



2\. \*\*False Negative Risk:\*\* A customer who shops frequently might still default on a loan. Our proxy would incorrectly label them as low-risk, leading to financial losses for the bank.



3\. \*\*Proxy Validity Risk:\*\* The correlation between shopping behavior and loan default might be weaker than assumed. Without actual default data, we cannot validate our proxy's accuracy.



4\. \*\*Regulatory Scrutiny:\*\* Regulators may question whether a proxy based solely on transaction history is fair and non-discriminatory. The bank must justify why this proxy is a reasonable stand-in for creditworthiness.



5\. \*\*Adverse Selection:\*\* If our proxy systematically mislabels certain customer segments, we might inadvertently target the wrong customers for loans or reject profitable segments.



\### Question 3: What are the key trade-offs between a simple, interpretable model (e.g., Logistic Regression with WoE) and a high-performance model (e.g., Gradient Boosting) in a regulated financial context?



\*\*Simple Model (Logistic Regression with WoE):\*\*



Advantages:

\- \*\*Transparency:\*\* Every coefficient has a clear interpretation. The risk officer can say "a one-unit increase in WoE-transacted frequency decreases default probability by X%."

\- \*\*Regulatory Compliance:\*\* Basel II regulators favor these models because they are auditable and non-discriminatory when properly built.

\- \*\*Stability:\*\* Logistic regression is less prone to overfitting and performs reliably on smaller datasets.

\- \*\*Fast Training and Inference:\*\* Can be trained in seconds and scores new customers instantly.



Disadvantages:

\- \*\*Linear Assumption:\*\* Assumes features have a linear relationship with log-odds of default, which rarely holds in real-world data.

\- \*\*Limited Interactions:\*\* Cannot automatically capture interactions between features (e.g., high frequency AND low monetary value might signal risk differently than either alone).

\- \*\*Lower Predictive Power:\*\* Typically achieves lower AUC-ROC compared to ensemble methods.



\*\*Complex Model (Gradient Boosting - XGBoost/LightGBM):\*\*



Advantages:

\- \*\*Higher Accuracy:\*\* Captures non-linear patterns, feature interactions, and complex decision boundaries.

\- \*\*Handles Mixed Data Types:\*\* Works well with both numerical and categorical features without extensive preprocessing.

\- \*\*Built-in Feature Importance:\*\* Provides relative importance scores, though less interpretable than logistic coefficients.

\- \*\*Better for Imbalanced Data:\*\* Handles class imbalance better with appropriate parameters.



Disadvantages:

\- \*\*Black Box Nature:\*\* Hard to explain why a specific customer received a particular score. Regulators may reject this model for primary decision-making.

\- \*\*Overfitting Risk:\*\* Complex models can memorize noise in the training data, degrading performance on new customers.

\- \*\*Slower Training and Inference:\*\* Requires more computational resources and time.

\- \*\*Difficulty in Auditing:\*\* Risk analysts cannot easily verify that the model isn't using prohibited features or creating biased decisions.



\*\*The Regulatory Trade-off in Practice:\*\*



In a Basel II-regulated environment, banks typically adopt a hybrid approach. The primary model for regulatory reporting and loan denial justifications remains interpretable (Logistic Regression with WoE). However, banks may use Gradient Boosting as a secondary "challenger model" to identify cases where the simple model might be wrong, or to segment customers for different interest rates.



For this project, given the proxy-based target and the need to satisfy Basel II requirements, I will prioritize interpretability while still comparing performance across both model types. The final recommendation will include justification based on the trade-off between regulatory acceptance and predictive accuracy. If the performance gap is small, the interpretable model wins. If Gradient Boosting substantially outperforms Logistic Regression, I will document how the model can be explained using SHAP (SHapley Additive exPlanations) values to maintain regulatory compliance.



\---



\## Key Takeaways from Business Understanding



| Concept | Implication for Our Project |

|---------|----------------------------|

| Basel II | Our model must be explainable and well-documented |

| Proxy Variable | We label infrequent shoppers as "high-risk" - acknowledge limitations |

| Simple vs Complex | Compare both, but lean toward interpretability |

| Documentation | Every decision goes in this README and final report |

