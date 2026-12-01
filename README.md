# Depression detection with the FCL architecture

This project explores binary text classification of social-media posts into `DEPR` (depressive) and `N-DEPR` (non-depressive). It is an experimental NLP project, not a medical diagnostic tool. Academic Projet.

## Algorithm

The model follows the FCL architecture: **FastText → CNN → LSTM → classification**.

1. **FastText embeddings** represent words as 100-dimensional vectors. Because FastText uses character n-grams, it can also build useful representations for rare or misspelled words.
2. **Two 1D convolutional layers** scan neighbouring word vectors to identify local textual patterns. Max-pooling reduces sequence length and dropout helps limit overfitting.
3. **An LSTM layer** processes the resulting sequence in order, capturing dependencies between patterns across the post.
4. **A dense layer with softmax** produces class probabilities for `DEPR` and `N-DEPR`.

## Methodological and algorithmic details

- **Data quality:** missing rows are removed; exact duplicate posts are collapsed, and texts associated with conflicting labels are excluded.
- **Leakage prevention:** the dataset is split into stratified training, validation and test sets before fitting the vocabulary and FastText embeddings. These are learned from the training set only.
- **Targeted text preprocessing:** contractions and typographic variants are normalised, subreddit names and URLs are removed, and lemmatisation uses part-of-speech tags. First-person pronouns and negations (such as `I`, `my`, `not` and `never`) are deliberately retained because they can carry important linguistic information.
- **Variable-length sequences:** the PyTorch implementation pads each batch only to its longest sequence. It propagates the true sequence lengths through the pooling layers, masks padded positions and uses packed sequences so the LSTM's final state is taken from the last real token rather than padding.
- **Controlled training:** random seeds are set for reproducibility. Training uses early stopping and restores the best validation checkpoint. The PyTorch model is trained in two phases: first with frozen embeddings, then with embeddings fine-tuned at a lower learning rate. Gradient clipping, learning-rate scheduling and mixed precision on GPU are also used.
- **Evaluation beyond accuracy:** the notebook includes a TF-IDF/logistic-regression baseline, multiple random seeds, architecture ablations, bootstrap confidence intervals and McNemar's test.
- **Robustness and confidence:** temperature scaling adjusts probability calibration using the validation set; a keyword-masking experiment checks whether predictions rely heavily on explicit clinical terms.

## Files

- `fcl_depression_detection.ipynb`: preprocessing, Keras and PyTorch implementations, training and experiments.
- `depression_30K.csv`: dataset used by the notebook.
- `requirements.txt`: Python dependencies.

## Run

1. Open the notebook in Google Colab or Jupyter.
2. Make sure `depression_30K.csv` is available at the path configured in `CONFIG["data_path"]`.
3. Install dependencies with `pip install -r requirements.txt`.
4. Run the notebook cells in order.

## Limitations

The model learns associations in the dataset labels; it does not diagnose depression or determine an individual's mental-health status. Its behaviour depends on the dataset, its labelling process and the evaluation setting. Any real-world use would require independent validation and appropriate human and ethical oversight.
