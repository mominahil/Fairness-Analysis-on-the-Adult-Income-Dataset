# Fairness and Bias Analysis in Income Prediction

## Project Overview

This project explores fairness and bias in machine learning models using the Adult Income dataset (UCI Machine Learning Repository). The goal is to predict whether an individual earns more than $50K/year while analyzing and mitigating gender-based disparities in model predictions.

The project demonstrates:
- Data preprocessing and feature encoding
- Logistic regression modeling
- Fairness evaluation using Fairlearn and AIF360
- Bias mitigation using Reweighing
- Visualization of disparities and performance metrics

## Dataset

- **Source**: UCI Adult Dataset
- **Features**: Age, Workclass, Education, Occupation, Relationship, Race, Sex, Hours per week, Capital gain/loss, Native country
- **Target**: Income (>50K or <=50K)
- **Protected attribute**: Sex (Male = 1, Female = 0)

## Methodology

### Data Preprocessing
- Handle missing values
- Encode categorical variables using one-hot encoding
- Map protected attribute sex to numeric

### Modeling
- Logistic Regression (baseline model)
- Train/test split: 80/20

### Fairness Metrics
- Accuracy, Precision, Recall, F1 Score (overall and by gender)
- **Demographic Parity Difference (DPD)**: difference in positive prediction rates
- **Equalized Odds Difference (EOD)**: difference in true positive rates

### Bias Mitigation
- Reweighing (AIF360) to assign instance weights and reduce gender bias

### Visualization
- Accuracy by gender
- ROC curves by gender
- Bar plots comparing fairness metrics

## Results and Analysis

### 1. Overall Model Performance

| Metric | Value |
|--------|-------|
| Accuracy | 84.67% |
| Precision | 74.41% |
| Recall | 60.26% |
| F1 Score | 66.59% |

**Interpretation:**
- The model correctly predicts income categories 84.67% of the time
- It identifies ~60% of high earners (recall), and 74% of positive predictions are correct (precision)
- F1 score balances precision and recall

### 2. Disparate Performance by Gender

| Gender | Accuracy | Precision | Recall | F1 Score |
|--------|----------|-----------|--------|----------|
| Female | 92.35% | 72.22% | 52.70% | 60.94% |
| Male | 80.97% | 74.74% | 61.54% | 67.51% |

**Key Findings:**
- **Accuracy paradox**: Females have higher accuracy (92.35%) than males (80.97%), but, 
- **Recall disparity**: Females are underidentified (52.70% vs 61.54%), meaning high-income women are systematically missed

### 3. Demographic Parity Difference (DPD)
- **Original model**: 18.19% → males predicted ">50K" at a higher rate
- **After Reweighing**: 4.61% → **74.6% reduction in disparity**

**Interpretation:**
Bias mitigation significantly reduces gender-based disparity in positive predictions.

### 4. Equalized Odds Difference (EOD)
- **Original model**: 8.84% difference in recall between males and females
- Females systematically underidentified, even when qualified

### 5. Visual Insights
- **Accuracy by Gender**: Misleading high accuracy for females
- **ROC Curves**: Female AUC = 0.926, Male AUC = 0.867; model conservative for high-income women
- **Fairness Metrics**: DPD > EOD, indicating stronger selection bias than prediction error imbalance

### 6. Root Causes of Bias
- **Data-driven bias**: fewer women in high-paying jobs historically
- **Proxy features**: occupation and education correlate with gender
- **Sample imbalance**: fewer high-earning women in dataset

### 8. Key Takeaways

| Metric | Finding | Severity |
|--------|---------|----------|
| Accuracy Gap | 11.38% (favors females) |
| Recall Gap | 8.84% (disfavors females) |
| DPD | 18.19% → 4.61% (after mitigation) |
| EOD | 8.84% |

## Critical Insights

### The Accuracy Trap
The higher accuracy for females (92.35%) is **misleading** because:
- It primarily reflects the model's ability to correctly predict the majority class (<=50K)
- Most women in the dataset earn <=50K, making "always predict <=50K" seem accurate
- **However, this masks systematic discrimination against qualified high-earning women**

### The Recall Crisis
The 8.84% recall gap is the **most concerning finding**:
- **52.70%** of high-earning women are correctly identified
- **61.54%** of high-earning men are correctly identified
- This means **nearly half of qualified women are systematically overlooked**

### Success of Bias Mitigation
The Reweighing technique achieved:
- **74.6% reduction** in demographic parity difference
- Reduced bias from 18.19% to 4.61%
- Demonstrates that algorithmic fairness interventions can be effective

### Key Code Components
1. Data preprocessing with missing value handling
2. One-hot encoding for categorical variables
3. Logistic regression baseline model
4. MetricFrame for fairness evaluation
5. Reweighing algorithm for bias mitigation
6. Comprehensive visualization suite



