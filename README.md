# 🧠 Embedding Explorer: Word2Vec from Scratch (NumPy)

An educational implementation of the **Word2Vec Skip-Gram model** built entirely from scratch using **Python and NumPy**. This project demonstrates how distributed word embeddings are learned without relying on libraries such as `gensim` or deep learning frameworks.

The repository includes implementations of both **Full Softmax** and **Negative Sampling**, allowing you to compare two popular Word2Vec training strategies and understand how word embeddings are created.

---

## 🚀 Features

* Word2Vec Skip-Gram implementation from scratch
* Full Softmax training
* Negative Sampling training
* Text preprocessing and tokenization
* Vocabulary creation
* Skip-Gram training pair generation
* Forward propagation
* Binary Cross-Entropy and Cross-Entropy loss
* Backpropagation and Gradient Descent
* Cosine similarity search
* Top-k similar word retrieval
* PCA visualization of learned embeddings

---

## 📂 Project Structure

```text
embedding-explorer/
│
├── app/
│   └── app.py
│
├── data/
│   └── corpus.txt
│
├── outputs/
├── notebooks/
│
├── src/
│   ├── preprocessing.py
│   ├── vocabulary.py
│   ├── dataset.py
│   ├── model.py
│   ├── model_negative.py
│   ├── negative_sampling.py
│   ├── trainer.py
│   ├── trainer_negative.py
│   ├── similarity.py
│   ├── similarity_search.py
│   ├── visualization.py
│   └── utils.py
│
├── main.py
├── main_negative.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/embedding-explorer.git
cd embedding-explorer
```

Create a virtual environment (optional but recommended):

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

### Full Softmax

```bash
python main.py
```

### Negative Sampling

```bash
python main_negative.py
```

---

## 📝 Example Output

```text
Vocabulary Size : 31
Training Pairs  : 206

Epoch 0   | Loss: 4.1586
Epoch 10  | Loss: 2.3730
Epoch 20  | Loss: 2.3050
...
Training Complete!
```

Example nearest words:

```text
CAT

dog          0.57
mouse        0.41
pets         0.39
ball         0.28
table        0.22
```

---

## 📊 PCA Visualization

After training, the learned word embeddings are projected into two dimensions using **Principal Component Analysis (PCA)**.

The visualization provides an intuitive way to observe how semantically related words are grouped together in the embedding space.

> *(Add a screenshot of the PCA plot here for a more attractive GitHub page.)*

---

## 🧩 How It Works

The project follows the complete Word2Vec training pipeline:

1. Preprocess the text corpus.
2. Build the vocabulary.
3. Generate Skip-Gram training pairs.
4. Initialize embedding matrices.
5. Perform forward propagation.
6. Compute the training loss.
7. Perform backpropagation.
8. Update embeddings using gradient descent.
9. Repeat for multiple epochs.
10. Explore the learned embeddings using cosine similarity and PCA.

---

## 📚 Concepts Implemented

* Word Embeddings
* Skip-Gram Architecture
* Full Softmax
* Negative Sampling
* Binary Cross-Entropy
* Cross-Entropy Loss
* Gradient Descent
* Backpropagation
* Cosine Similarity
* Principal Component Analysis (PCA)

---

## 🛠️ Built With

* Python
* NumPy
* Pandas
* Matplotlib
* Scikit-learn

---

## 🎯 Learning Outcomes

This project was built to gain a deeper understanding of how Word2Vec works internally instead of relying on high-level libraries.

Key takeaways include:

* Understanding distributed word representations
* Implementing neural network training from scratch
* Understanding gradient-based optimization
* Comparing Full Softmax with Negative Sampling
* Exploring learned embeddings using similarity search and visualization

---

## 🔮 Future Improvements

Possible extensions include:

* Continuous Bag of Words (CBOW)
* Hierarchical Softmax
* Subword embeddings (FastText)
* Interactive embedding explorer
* t-SNE or UMAP visualization
* Larger real-world text corpora

---

## 📄 License

This project is intended for educational and learning purposes.
