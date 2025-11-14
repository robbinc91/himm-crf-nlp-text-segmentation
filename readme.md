
# Multilingual Text Segmentation using HMM and CRF

A Python implementation of Hidden Markov Models (HMM) and Conditional Random Fields (CRF) for multilingual text segmentation and language identification. This project was developed as part of a Bachelor's thesis in Computer Science focused on natural language processing and sequence labeling.

## 📋 Project Overview

This system provides robust text segmentation and language identification capabilities for multilingual documents. It leverages statistical machine learning approaches to handle complex text segmentation tasks across multiple languages and character sets.

## 🏗️ Architecture

The project consists of several key components:

### Core Modules:
- **`FeaturesExtraction.py`** - Feature extraction pipeline for both HMM and CRF models
- **`hmm.py`** - Hidden Markov Model implementation with Viterbi algorithm
- **`crf.py`** - Conditional Random Fields implementation with optimization
- **`taggers.py`** - Wrapper classes for both HMM and CRF taggers
- **`CharSet.py`** - Comprehensive Unicode character set handling

### Supporting Modules:
- **`crf_tagger.py`** - CRF-specific tagging implementation
- **`run.py`** - Main execution script for model training and evaluation

## 🚀 Features

- **Multilingual Support**: Handles diverse writing systems including Latin, Cyrillic, Arabic, Chinese, Japanese, Korean, and many more
- **Dual Model Approach**: Implements both HMM and CRF for comparative analysis
- **Flexible Feature Extraction**: Supports n-gram features (character and word level)
- **Comprehensive Character Encoding**: Full Unicode support with character set identification
- **Batch Processing**: Efficient handling of document collections

## 📊 Model Capabilities

### Hidden Markov Model (HMM)
- Viterbi algorithm for optimal path finding
- Probability distribution handling
- State transition modeling
- Emission probability calculations

### Conditional Random Fields (CRF)
- Feature function implementation
- Gradient-based optimization
- Regularization support
- Sequence prediction

## 🛠️ Installation & Setup

### Prerequisites
```bash
pip install nltk numpy scipy
```

### Required Dependencies
- Python 2.7
- NLTK (Natural Language Toolkit)
- NumPy
- SciPy

## ⚙️ Configuration

### Feature Types
- **Character n-grams**: n=1 to 6
- **Word-level features**: n=0 with words=True
- **Transition features**: Language-to-language transitions

### Model Parameters
- **HMM**: n-gram size, transition flags
- **CRF**: Feature functions, regularization parameters

## 📈 Performance

The system is designed to handle:
- Sentence segmentation
- Language identification
- Text classification
- Sequence labeling tasks

## 🔬 Research Applications

This implementation is particularly useful for:
- Multilingual NLP research
- Language identification systems
- Text segmentation studies
- Comparative analysis of HMM vs CRF approaches
- Educational purposes for understanding sequence labeling

## 📄 License

This project is open source. Please include appropriate attribution when using the code.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for improvements and bug fixes.
