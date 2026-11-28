# Financial News Sentiment Classification with Machine Learning

This repository contains two Python research components for financial news sentiment classification.

## Main classification experiments

`assignment/` contains data processing, feature extraction, model training, evaluation, and plotting modules for Twitter Financial News Sentiment and Financial PhraseBank. It compares Multinomial Naive Bayes, logistic regression, and linear SVM with TF-IDF word unigrams, word unigrams plus bigrams, and character n-grams. Development Macro-F1 determines model selection.

The package separates dataset pipelines, model definitions, and reporting. Its original dependency pins are preserved in `assignment/requirements.txt`.

## Mixed earnings experiments

`mixed_earnings/` contains `run_experiment.py` and `plot_results.py`, copied from the member 2 mixed earnings experiment. The experiment examines sentiment predictions for earnings headlines containing mixed signals, including changes in clause order and controlled wording. It compares unigram and unigram-plus-bigram logistic regression models. These models use their own feature settings, which differ from the main classification experiment.

Dependencies include NumPy, scikit-learn, threadpoolctl, and Matplotlib.

This component requires separately supplied inputs: `twitter_train.csv`, the original `数据分析材料(1).zip` archive containing the held-out prediction CSV, and an audited `external_events.csv` register. The plotting script consumes generated `figure_data.json`. These inputs and generated results are not included in this code-only repository.

## Repository scope

Only source code, dependency declarations, this README, and Git exclusion rules are included. Datasets, trained models, generated results, figures, Word documents, research notes, and operating instructions are excluded.

The original Twitter analysis identified overlapping cleaned texts across training and test sets. Its reported evaluation should therefore be interpreted with that limitation; this upload does not rerun or revise the experiments.
