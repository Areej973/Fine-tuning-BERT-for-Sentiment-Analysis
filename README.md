# Fine tuning BERT for Sentiment-Analysis

This repository contains a complete pipeline to build, train, fine-tune, and evaluate a Deep Learning model based on Google's BERT (Bidirectional Encoder Representations from Transformers) architecture. The project is designed to classify text data—specifically social media tweets—into target categories, such as identifying complaints versus non-complaints, using PyTorch and the Hugging Face Transformers library.

## Project Overview

Traditional Natural Language Processing (NLP) models like Naive Bayes with TF-IDF offer a solid baseline but struggle with contextual nuances. Word meanings can shift radically depending on the surrounding sentence structure. 

By leveraging **Transfer Learning** through BERT (`bert-base-uncased`), this project implements a highly efficient classifier. By adding a single hidden-layer neural network classifier head on top of the pre-trained BERT structure, the model achieves near state-of-the-art performance. Due to BERT's vast pre-training on massive linguistic corpora, it encodes a deep understanding of grammar and semantics, enabling excellent generalization within only 2 to 4 epochs on a relatively small dataset (e.g., 3,400 samples).

---

## Features

* **Text Preprocessing:** Automated cleaning of social media noise, including the removal of user mentions (`@name`), fixing HTML character encodings (e.g., converting `&amp;` to `&`), and stripping trailing whitespaces.
* **Dynamic Max-Length Calculation:** Evaluates the token length across both training and test data splits to select an optimal `MAX_LEN`, preserving GPU memory and preventing unnecessary padding overhead.
* **PyTorch Data Pipeline:** Implements organized data loaders utilizing `TensorDataset`, `RandomSampler` for unbiased training, and `SequentialSampler` for orderly evaluation.
* **Full Fine-Tuning Support:** Features a custom `BertClassifier` module with an optional parameter to either freeze BERT parameters (Feature Extraction) or fully fine-tune them.
* **Advanced Learning Schedule:** Employs the `AdamW` optimizer paired with a linear learning rate decay scheduler with warmup steps to stabilize optimization paths.
* **Robust Evaluation Metrics:** Captures real-time training vs. validation loss, calculates accuracy percentages per epoch, and supports ROC-AUC curve plotting.

---

## Architecture Diagram



The model feeds tokenized sequences and attention masks into the BERT backbone. It extracts the contextual vector representing the special `[CLS]` token from the final hidden layer, which acts as a summary representation of the entire text. This vector is then routed into a custom feed-forward neural network classifier:

1. **Linear Layer:** Inputs 768 features from BERT and compresses them into a hidden dimension of 50.
2. **Activation Function:** Applies a Rectified Linear Unit (ReLU) to capture non-linear relationships.
3. **Output Layer:** Maps the hidden states down to 2 logits representing the target classes.

---

## Installation and Requirements

To run this project, make sure you have Python 3.8+ installed along with a CUDA-supported GPU environment for optimal training speeds. Install the required packages via `pip`:

```bash
pip install torch transformers numpy pandas scikit-learn

Code Workflow

The source files follow a logical sequence to execute the entire experiment:
1. Data Cleaning and Sample Verification
Python

# Cleans the text noise and prints a sample comparison
print('Original: ', X[0])
print('Processed: ', text_preprocessing(X[0]))

2. Length Optimization and Tokenization
Python

# Analyzes text tokens to set efficient max_length boundaries
encoded_tweets = [tokenizer.encode(sent, add_special_tokens=True) for sent in all_tweets]
max_len = max([len(sent) for sent in encoded_tweets])

3. Pipeline Ingestion
Python

# Packs variables into PyTorch DataLoaders
train_data = TensorDataset(train_inputs, train_masks, train_labels)
train_dataloader = DataLoader(train_data, sampler=RandomSampler(train_data), batch_size=32)

4. Initialization and Training Loop
Python

# Establishes reproducibility, initializes parameters, and runs training loops
set_seed(42)
bert_classifier, optimizer, scheduler = initialize_model(epochs=2)
train(bert_classifier, train_dataloader, val_dataloader, epochs=2, evaluation=True)

5. Final Dataset Training and Prediction
Python

# Combines training and validation splits for maximum data exposure before deployment
full_train_data = torch.utils.data.ConcatDataset([train_data, val_data])
full_train_dataloader = DataLoader(full_train_data, sampler=RandomSampler(full_train_data), batch_size=32)

# Runs full model training and predicts probabilities on hidden test features
train(bert_classifier, full_train_dataloader, epochs=2)
test_probs = bert_predict(bert_classifier, test_dataloader)

Results and Performance

By utilizing a pre-trained language backbone, the training process stabilizes very quickly. The results show a remarkable performance boost compared to classic machine learning models:

    Baseline Approach (Naive Bayes + TF-IDF): Solid performance, but drops significant nuances in syntax and word arrangements.

    Fine-Tuned BERT Classifier: Outperforms the baseline method by approximately 10 accuracy points, demonstrating the absolute effectiveness of Transfer Learning on limited text corpora.
