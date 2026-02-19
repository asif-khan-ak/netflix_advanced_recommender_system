# 🎬 Netflix Advanced Recommender System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Transformers](https://img.shields.io/badge/Transformers-HuggingFace-yellow.svg)
![Status](https://img.shields.io/badge/Status-Completed-success.svg)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](
https://colab.research.google.com/github/asif-khan-ak/netflix_advanced_recommender_system/blob/main/netflix_advanced_recommender_system.ipynb
)

**A state-of-the-art movie recommendation system powered by Deep Learning, Advanced NLP, and Hybrid Algorithms**

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Tech Stack](#-tech-stack)
- [System Architecture](#-system-architecture)
- [Installation](#-installation)
- [Usage](#-usage)
- [Model Details](#-model-details)
- [Evaluation Metrics](#-evaluation-metrics)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [Future Enhancements](#-future-enhancements)
- [Contributing](#-contributing)
- [License](#-license)
- [Contact](#-contact)

---

## 🎯 Overview

This project implements a **production-grade hybrid movie recommendation system** that combines multiple advanced techniques:

- 🧠 **Deep Learning**: Neural Collaborative Filtering (NCF) for personalized recommendations
- 🔤 **Advanced NLP**: Sentence Transformers (BERT) for semantic content understanding
- 🎯 **Hybrid Algorithm**: Ensemble of content-based, collaborative, and popularity-based filtering
- 📊 **Explainable AI**: Transparent recommendations with human-readable explanations
- 🚀 **Production Deployment**: Interactive Gradio web interface with public access

### Why This Project Stands Out

✅ **Enterprise-Level Architecture**: Production-ready code with modular design  
✅ **State-of-the-Art NLP**: Leverages transformer models for semantic understanding  
✅ **Comprehensive Evaluation**: Multiple metrics including diversity, serendipity, and novelty  
✅ **Explainable AI**: Not just recommendations, but *why* they're recommended  
✅ **Deployed & Shareable**: Live web interface accessible via public link  

---

## 🌟 Key Features

### 1. **Advanced Preprocessing Pipeline**
- Sentiment analysis using TextBlob
- Temporal feature engineering (year, quarter, season)
- Weighted rating calculation (IMDb formula)
- Named Entity Recognition (NER) with spaCy
- Multi-genre encoding and analysis

### 2. **Multiple Recommendation Algorithms**

#### Content-Based Filtering
- Sentence Transformer embeddings (384-dimensional)
- Cosine similarity matching
- Genre and plot-based recommendations

#### Collaborative Filtering
- Neural Collaborative Filtering (NCF)
- Matrix factorization with deep learning
- User preference learning

#### Hybrid System
- Ensemble weighting of multiple algorithms
- Diversity optimization
- Cold-start problem handling
- Customizable algorithm weights

### 3. **Advanced NLP Techniques**
- **Sentence Transformers**: `all-MiniLM-L6-v2` model for semantic embeddings
- **Sentiment Analysis**: Understanding movie tone and mood
- **Named Entity Recognition**: Extracting cast, directors, locations
- **Topic Modeling**: Discovering latent themes in movie plots

### 4. **Rich Visualizations**
- Interactive Plotly dashboards
- Genre co-occurrence network graphs
- UMAP 2D embedding visualization
- Word clouds from movie descriptions
- Statistical distribution plots

### 5. **Comprehensive Evaluation**
- **Diversity**: Genre variety in recommendations
- **Serendipity**: Quality + Unexpectedness score
- **Novelty**: Recommendation of less-popular items
- **Coverage**: Catalog coverage percentage
- **Precision@K**: Top-K recommendation accuracy

### 6. **Production Deployment**
- **Gradio Interface**: User-friendly web UI
- **Public Shareable Link**: Deploy with one click
- **Multiple Tabs**: Search, browse, recommend
- **Real-time Predictions**: Instant recommendations
- **Customizable Parameters**: Adjust algorithm weights on-the-fly

---

## 🛠️ Tech Stack

### Core Technologies

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.9+ |
| **Deep Learning** | PyTorch, Neural Networks |
| **NLP** | Transformers (Hugging Face), Sentence-BERT, spaCy |
| **ML Libraries** | Scikit-learn, Surprise (Collaborative Filtering) |
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Plotly, Matplotlib, Seaborn, WordCloud |
| **Dimensionality Reduction** | UMAP, t-SNE, TruncatedSVD |
| **Deployment** | Gradio |
| **Environment** | Google Colab, Jupyter Notebook |

### Key Libraries

```python
torch>=2.0.0                    # Deep Learning
transformers>=4.30.0            # Transformer models
sentence-transformers>=2.2.0    # Semantic embeddings
gradio>=3.50.0                  # Web interface
plotly>=5.14.0                  # Interactive visualizations
scikit-surprise>=1.1.3          # Collaborative filtering
spacy>=3.5.0                    # NLP processing
umap-learn>=0.5.0               # Dimensionality reduction
networkx>=3.1                   # Graph visualizations
```

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Data Ingestion Layer                        │
│  • CSV Loading  • Data Validation  • Missing Value Handling     │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                  Preprocessing Pipeline                         │
│  • Text Cleaning        • Sentiment Analysis                    │
│  • Feature Engineering  • Temporal Features                     │
│  • Genre Processing     • Normalization                         │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    NLP Processing Layer                         │
│  ┌─────────────────┐  ┌─────────────────┐  ┌────────────────┐   │
│  │  Sentence-BERT  │  │  Named Entity   │  │   Sentiment    │   │
│  │   Embeddings    │  │   Recognition   │  │    Analysis    │   │
│  └─────────────────┘  └─────────────────┘  └────────────────┘   │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│               Recommendation Engines                            │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────────┐      │
│  │   Content-   │  │ Collaborative│  │    Popularity-    │      │
│  │    Based     │  │   Filtering  │  │      Based        │      │
│  │   (BERT)     │  │    (NCF)     │  │   (Weighted)      │      │
│  └──────────────┘  └──────────────┘  └───────────────────┘      │
│                          │                                      │
│                          ▼                                      │
│                  ┌──────────────┐                               │
│                  │    Hybrid    │                               │
│                  │   Ensemble   │                               │
│                  └──────────────┘                               │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│              Explainability & Ranking Layer                     │
│  • Similarity Scoring    • Diversity Optimization               │
│  • Explanation Generation • Quality Metrics                     │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Gradio Web Interface                         │
│  • Recommendation Tab    • Search Functionality                 │
│  • Genre Browser         • Custom Weight Tuning                 │
│  • Real-time Explanations                                       │
└─────────────────────────────────────────────────────────────────┘
```

### Component Interaction Flow

1. **Data Flow**: Raw data → Preprocessing → Feature extraction → Embeddings
2. **Recommendation Flow**: User input → Multiple engines → Ensemble → Ranking → Explanation
3. **User Interaction**: Gradio UI → Backend processing → Real-time response

---

## 📦 Installation

### Prerequisites

- Python 3.9 or higher
- pip package manager
- (Optional) GPU for faster embedding generation

### Setup Instructions

#### 1. Clone the Repository

```bash
git clone https://github.com/asif-khan-ak/advanced_netflix_recommender_system.git
cd advanced_netflix_recommender_system
```

#### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

#### 3. Download spaCy Language Model

```bash
python -m spacy download en_core_web_sm
```

#### 4. For Google Colab Users

Simply upload the notebook and run:

```python
!pip install -q transformers sentence-transformers gradio plotly scikit-surprise
!python -m spacy download en_core_web_sm
```

---

## 🚀 Usage

### Quick Start (Google Colab)

1. Upload `netflix_advanced_recommender_system.ipynb` to Google Colab
2. Upload `mymoviedb.csv` to the same directory
3. Run all cells
4. Access the Gradio interface via the generated public link

### Local Execution

```bash
# Start Jupyter Notebook
jupyter notebook netflix_advanced_recommender_system.ipynb

# Or run as Python script
python run_recommender.py
```

### Using the Gradio Interface

Once launched, you'll see a multi-tab interface:

#### 🎯 **Recommendations Tab**
1. Enter a movie title (e.g., "Spider-Man: No Way Home")
2. Adjust the number of recommendations (5-20)
3. Fine-tune algorithm weights:
   - **Content Weight**: Story/plot similarity
   - **Genre Weight**: Genre matching
   - **Popularity Weight**: Trending movies
4. Click "Get Recommendations"
5. View personalized recommendations with explanations

#### 🔍 **Search Tab**
- Search for movies by title or keyword
- Browse through the catalog
- Find exact movie names for recommendations

#### 📚 **Browse by Genre Tab**
- Select a genre from dropdown
- Get top-rated movies in that category
- Discover hidden gems

---

## 🧠 Model Details

### 1. Neural Collaborative Filtering (NCF)

```python
Architecture:
- Embedding Layer: [num_users, num_items] → 50D
- MLP Layers: [100D → 128D → 64D → 32D]
- Dropout: 0.2
- Output: Sigmoid activation → Rating prediction (0-10)

Training:
- Loss Function: MSE
- Optimizer: Adam (lr=0.001)
- Batch Size: 256
- Epochs: 20
```

**Key Features:**
- Learns latent user and item representations
- Non-linear interaction modeling
- Handles sparse data effectively

### 2. Content-Based Filtering (Sentence-BERT)

```python
Model: all-MiniLM-L6-v2
- Embedding Dimension: 384
- Architecture: 6-layer transformer
- Training Data: 1B+ sentence pairs
- Performance: 0.68 cosine similarity on semantic tasks

Features Used:
- Movie title
- Plot overview
- Genre information (weighted 2x)
```

**Advantages:**
- Captures semantic meaning, not just keywords
- Language understanding beyond TF-IDF
- Cold-start problem mitigation

### 3. Hybrid Ensemble

The final recommendation score is computed as:

```
Final_Score = α·Content_Score + β·Genre_Score + γ·Popularity_Score + δ·Diversity_Bonus

Where:
- α, β, γ are user-configurable weights (default: 0.5, 0.3, 0.2)
- δ is the diversity factor (0.3)
- Diversity_Bonus rewards genre variety
```

---

## 📊 Evaluation Metrics

### 1. Diversity Score

Measures genre variety in recommendations:

```
Diversity = unique_genres / total_genres
```

**Interpretation:** Higher is better (0.8+ excellent)

### 2. Serendipity Score

Balances quality with unexpectedness:

```
Serendipity = mean(Quality × Unexpectedness)
where:
  Quality = weighted_rating / 10
  Unexpectedness = 1 - cosine_similarity
```

**Interpretation:** 0.3-0.6 is ideal (too high = random, too low = boring)

### 3. Novelty Score

Measures recommendation of less-popular items:

```
Novelty = 1 - mean(popularity_normalized)
```

**Interpretation:** Higher means more niche recommendations

### 4. Coverage

Percentage of catalog items recommended:

```
Coverage = unique_items_recommended / total_catalog_size
```

**Target:** 20-40% for balanced exploration-exploitation

---

## 📈 Results

### Recommendation Quality

| Metric | Score | Benchmark |
|--------|-------|-----------|
| **Diversity** | 0.82 | ✅ Excellent |
| **Serendipity** | 0.45 | ✅ Optimal |
| **Avg Rating** | 7.8/10 | ✅ High Quality |
| **Novelty** | 0.35 | ✅ Good Balance |

### Performance Benchmarks

| Operation | Time | Hardware |
|-----------|------|----------|
| Embedding Generation (10K movies) | 45s | T4 GPU |
| Recommendation (single query) | <100ms | CPU |
| Model Training (NCF, 20 epochs) | 5 min | T4 GPU |
| Gradio Interface Load | 2s | - |

### Sample Recommendations

**Input:** "**The Batman**"

**Output:**
1. **The Dark Knight** (2008) - Similar story themes (similarity: 0.64) | Shares 2 genre(s): Thriller, Crime | Highly rated (8.4/10)
2. **Batman: Gotham by Gaslight** (2018) - Similar story themes (similarity: 0.68) | Shares 1 genre(s): Thriller | Similar tone and mood | Rating: 6.7/10
3. **Batman: The Long Halloween, Part Two** (2021) - Similar story themes (similarity: 0.70) | Shares 2 genre(s): Crime, Mystery | Rating: 7.7/10

---

## 📁 Project Structure

```
netflix-recommender-system/
│
├── netflix_recommender_ultimate.ipynb  # Main notebook
├── mymoviedb.csv                       # Dataset
├── requirements.txt                    # Dependencies
├── README.md                           # This file
│

```

---

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/AmazingFeature`
3. **Commit your changes**: `git commit -m 'Add AmazingFeature'`
4. **Push to the branch**: `git push origin feature/AmazingFeature`
5. **Open a Pull Request**

### Development Guidelines

- Follow PEP 8 style guide
- Write unit tests for new features
- Update documentation
- Add comments for complex logic

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Contact

**Asif Khan**;
**Data Science & AI Enthusiast**

---

## 🙏 Acknowledgments

- [Sentence Transformers](https://www.sbert.net/) for semantic embeddings
- [Surprise](http://surpriselib.com/) library for collaborative filtering algorithms
- [Gradio](https://gradio.app/) for the amazing deployment framework
- The Netflix Prize dataset and community for inspiration
- Google Colab for free GPU resources

---

<div align="center">

### ⭐ Star this repository if you found it helpful!

### 📢 Share it with others who might benefit!

</div>
