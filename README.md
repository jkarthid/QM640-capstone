# QM 640 Capstone: Predicting Secondary School Student Performance

## Project Overview

This repository contains the complete data, code, and documentation for the QM 640 Data Analytics Capstone project at Walsh College. The project analyzes the UCI Student Performance dataset to identify factors that predict secondary school student academic performance.

## Research Questions

- **RQ1:** Is there a significant difference in high-performing students between those with and without family educational support?
- **RQ2:** Is there a significant difference in mean final grades between students with high vs. low study time?
- **RQ3:** Can demographic, social, family, and academic variables predict final grades?
- **RQ4:** Can distinct student profiles be identified through cluster analysis?

## Sample Size

Final sample size: **N = 198** (maximum across RQ1–RQ4 power analyses)

## Repository Structure

```
QM640-capstone/
├── data/
│   ├── student-mat.csv      # Mathematics student data (395 observations)
│   ├── student-por.csv      # Portuguese language student data (649 observations)
│   └── student-merge.R      # R script to merge datasets
├── code/
│   └── analysis.py          # Complete analysis code
├── tex/
│   ├── synopsis.tex         # LaTeX source for the synopsis
│   └── synopsis.pdf         # Compiled PDF
└── README.md                # This file
```

## Data Source

- **Kaggle:** https://www.kaggle.com/datasets/uciml/student-alcohol-consumption
- **UCI ML Repository:** https://archive.ics.uci.edu/ml/datasets/STUDENT+ALCOHOL+CONSUMPTION
- **License:** CC0 (Public Domain)
- **Citation:** Cortez, P., & Silva, A. (2008). Using data mining to predict secondary school student performance. In *Proceedings of 5th FUture BUsiness TEChnology Conference (FUBUTEC 2008)* (pp. 5–12). EUROSIS.

## Installation & Usage

### Prerequisites

- Python 3.10+
- pip

### Setup

```bash
git clone https://github.com/jkarthid/QM640-capstone.git
cd QM640-capstone
pip install pandas numpy scipy scikit-learn matplotlib
```

### Run Analysis

```bash
python code/analysis.py
```

## Data Dictionary

| Variable | Type | Meaning |
|----------|------|---------|
| school | Binary | Student's school (GP or MS) |
| sex | Binary | Student's sex (F or M) |
| age | Numeric | Student's age (15–22) |
| address | Binary | Home address type (U = urban, R = rural) |
| famsize | Binary | Family size (LE3 or GT3) |
| Pstatus | Binary | Parents' cohabitation status (T or A) |
| Medu | Numeric | Mother's education (0–4) |
| Fedu | Numeric | Father's education (0–4) |
| Mjob | Nominal | Mother's job |
| Fjob | Nominal | Father's job |
| reason | Nominal | Reason to choose this school |
| guardian | Nominal | Student's guardian |
| traveltime | Numeric | Home-to-school travel time (1–4) |
| studytime | Numeric | Weekly study time (1–4) |
| failures | Numeric | Number of past class failures (0–4) |
| schoolsup | Binary | Extra educational support (yes/no) |
| famsup | Binary | Family educational support (yes/no) |
| paid | Binary | Extra paid classes (yes/no) |
| activities | Binary | Extra-curricular activities (yes/no) |
| nursery | Binary | Attended nursery school (yes/no) |
| higher | Binary | Wants higher education (yes/no) |
| internet | Binary | Internet access at home (yes/no) |
| romantic | Binary | In a romantic relationship (yes/no) |
| famrel | Numeric | Quality of family relationships (1–5) |
| freetime | Numeric | Free time after school (1–5) |
| goout | Numeric | Going out with friends (1–5) |
| Dalc | Numeric | Workday alcohol consumption (1–5) |
| Walc | Numeric | Weekend alcohol consumption (1–5) |
| health | Numeric | Current health status (1–5) |
| absences | Numeric | Number of school absences (0–93) |
| G1 | Numeric | First period grade (0–20) |
| G2 | Numeric | Second period grade (0–20) |
| G3 | Numeric | Final grade (0–20) — **Primary outcome** |

## License

This project uses the CC0 (Public Domain) dataset from UCI Machine Learning Repository.
