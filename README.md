# Financial News Sentiment Classification

This repository contains two Python research components for financial news sentiment classification.

## Main classification experiments by Hu Qiyue

`assignment_HuQiyue/` contains the data processing, feature extraction, model training, evaluation, and plotting modules for Twitter Financial News Sentiment and Financial PhraseBank. The experiments compare Multinomial Naive Bayes, logistic regression, and linear SVM with three TF-IDF representations: word unigrams, word unigrams plus bigrams, and character n-grams. Models are selected using development Macro-F1.

The repository also includes experimental results. The [Twitter evaluation reports](assignment_HuQiyue/outputs/reports/) contain results for all nine classifier–feature combinations. Each model directory includes:

- `classification_report.csv`: per-class precision, recall, F1-score, and support, together with accuracy and macro and weighted averages.
- `confusion_matrix.csv`: numerical confusion matrix for the Bearish, Bullish, and Neutral classes.
- `confusion_matrix.png`: a visualization of the confusion matrix.

These reports support comparisons across models and feature representations, including analysis of class-specific performance and misclassification patterns.

The package separates dataset pipelines, model definitions, and reporting. Dependency versions are specified in `assignment_HuQiyue/requirements.txt`.

## Mixed earnings experiments  by Mu Kaiyuan

`mixed_earnings/` contains `run_experiment.py` and `plot_results.py`, copied from the member 2 mixed earnings experiment. The experiment examines sentiment predictions for earnings headlines containing mixed signals, including changes in clause order and controlled wording. It compares unigram and unigram-plus-bigram logistic regression models. These models use their own feature settings, which differ from the main classification experiment.

Dependencies include NumPy, scikit-learn, threadpoolctl, and Matplotlib.

This component requires separately supplied inputs: `twitter_train.csv`, the original `数据分析材料(1).zip` archive containing the held-out prediction CSV, and an audited `external_events.csv` register. The plotting script consumes generated `figure_data.json`. These inputs and generated results are not included in this code-only repository.

## Repository scope

The original Twitter analysis identified overlapping cleaned texts across training and test sets. Its reported evaluation should therefore be interpreted with that limitation.
