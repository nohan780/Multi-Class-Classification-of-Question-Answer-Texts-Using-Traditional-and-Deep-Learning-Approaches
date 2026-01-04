# Multi-Class-Classification-of-Question-Answer-Texts-Using-Traditional-and-Deep-Learning-Approaches

This repository contains the implementation for our research on classifying Question-Answer (QA) texts into ten distinct categories using both Traditional Machine Learning and Deep Learning approaches.

## Dataset
You can access the dataset used for this project here:
**https://www.kaggle.com/datasets/moonknight780/question-answer-classification-dataset/data**

## Project Objective
To automate the categorization of short and noisy QA texts to improve search and knowledge management on QA platforms.

## Approach
We compared multiple architectures to identify the most effective classification strategy:

* **Data**: ~280k balanced QA pairs across 10 categories (e.g., Computers, Sports, Finance).
* **Preprocessing**: Extensive cleaning pipeline (noise removal, lemmatization, stopword filtering).
* **Feature Representation**: Compared BoW, TF-IDF, pre-trained GloVe, and domain-specific Skip-gram embeddings.
* **Models**:
    * **Traditional ML**: Random Forest, Logistic Regression, Naive Bayes.
    * **Deep Learning**: DNN, SimpleRNN, LSTM, GRU, and Bidirectional variants.

## Key Results
* **Best Overall**: GRU architecture with Skip-gram embeddings achieved the highest accuracy of **72.52%**.
* **Best Traditional**: Logistic Regression with TF-IDF performed surprisingly well as a baseline (**70.21%**).

## Usage
The `.ipynb` files in this repository contain the complete source code for data preprocessing, model training, and evaluation.
