# 🕵️ Fake Job Post Detection

An NLP and Machine Learning based system that detects whether a job posting is **Real** or **Fake/Fraudulent**.

The project uses Natural Language Processing (NLP) techniques to transform job-posting text into numerical features using **TF-IDF**, followed by machine learning classification models. Among the evaluated models, **Linear SVM** achieved the best performance with a mean F1-score of approximately **0.984451**.

---
## 🔎 Overview

Online job platforms contain thousands of job advertisements posted every day. While most are legitimate, fraudulent job postings can be used to:

- Collect personal information
- Conduct financial scams
- Steal credentials
- Mislead job seekers
- Promote fraudulent recruitment schemes

Manually verifying every job posting is difficult.

This project addresses the problem using **Machine Learning and NLP** to automatically classify job postings as:

> 🟢 **Real Job Posting**

or

> 🔴 **Fake Job Posting**

---

## ❗ Problem Statement

Build a machine learning system capable of identifying potentially fraudulent job postings based on the textual and structured information contained within the posting.

The system learns patterns from previously labeled job postings and uses those patterns to classify new job advertisements.

---
## 🎯 Objectives

The main objectives of this project are:

1. Perform preprocessing on job-posting data.
2. Clean and normalize textual information.
3. Convert textual data into numerical representations using **TF-IDF**.
4. Train multiple machine learning classification models.
5. Compare the performance of different models.
6. Select the best-performing model.
7. Save the trained model for future predictions.
8. Provide an easy-to-use interface using **Gradio**.
9. Predict whether a new job posting is likely to be real or fraudulent.

---

## ✨ Features

- 📝 Accepts job-posting text as input
- 🧹 NLP-based text preprocessing
- 🔤 TF-IDF feature extraction
- 🤖 Multiple ML classifiers
- 🏆 Linear SVM based final classifier
- 📊 Model evaluation using F1-score
- 💾 Saved trained model using Pickle
- 🌐 Interactive Gradio interface
- ⚡ Fast predictions after model loading

---
