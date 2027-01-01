# 🍷 Wine Quality Prediction - ML Zoomcamp Project

## Problem Description

**Context:** Wine quality assessment is crucial for wineries, distributors, and consumers. Traditional quality evaluation relies on expert sommeliers conducting sensory analysis, which is subjective, time-consuming, and expensive. 

**Problem:** Can we predict wine quality objectively using physicochemical properties measured through laboratory tests?

**Solution:** This project builds a machine learning model that predicts wine quality based on 11 physicochemical properties (acidity, pH, alcohol content, etc.), providing:
1. **Regression Model**: Predicts exact quality score (0-10 scale)
2. **Classification Model**: Classifies wine as "Good" (≥7) or "Average" (<7)

**Business Value:**
- 🏭 **Winemakers**: Optimize production processes by identifying key quality factors
- 🔬 **Quality Control**: Early detection of quality issues before bottling
- 💰 **Pricing**: Data-driven pricing based on predicted quality
- 🛒 **Consumers**: Make informed purchasing decisions

---

## Dataset

**Source:** [UCI Machine Learning Repository - Wine Quality Dataset](https://archive.ics.uci.edu/ml/datasets/wine+quality)

**Description:**
- **Samples**: 1,599 red wine samples
- **Features**: 11 physicochemical properties
- **Target**: Quality score (0-10) based on sensory evaluation

**Features:**
1. `fixed acidity` - Tartaric acid content (g/dm³)
2. `volatile acidity` - Acetic acid content (g/dm³)
3. `citric acid` - Freshness factor (g/dm³)
4. `residual sugar` - Sugar after fermentation (g/dm³)
5. `chlorides` - Salt content (g/dm³)
6. `free sulfur dioxide` - Free SO₂ (mg/dm³)
7. `total sulfur dioxide` - Total SO₂ (mg/dm³)
8. `density` - Wine density (g/cm³)
9. `pH` - Acidity level (0-14 scale)
10. `sulphates` - Potassium sulphate (g/dm³)
11. `alcohol` - Alcohol percentage (%)

**Dataset included in repository:** `winequality-red.csv`

---

## Project Structure

```
MLZoomcampProject1/
├── winequality-red.csv          # Dataset used by train.py (wine.csv is a copy)
├── notebook.ipynb               # EDA and modeling
├── train.py                     # Training script
├── predict.py                   # Flask API service
├── test_api.py                  # API testing script
├── wine_quality_streamlit.py    # Bonus: Streamlit web app
├── wine_quality_regressor.pkl   # Trained regression model
├── wine_quality_classifier.pkl  # Trained classification model
├── feature_scaler.pkl           # Feature scaler
├── requirements.txt             # Python dependencies for training and the API
└── Dockerfile                   # Docker configuration
```

---

## Key Findings from EDA

### Data Overview
- No missing values ✓
- Quality scores range from 3 to 8 (most wines are 5-6)
- Only 13.6% of wines are "good quality" (≥7) - **class imbalance**

### Most Important Features
1. **Alcohol** (+) - Higher alcohol → Better quality
2. **Volatile Acidity** (-) - Too much → Vinegar taste
3. **Sulphates** (+) - Preservative quality
4. **Citric Acid** (+) - Adds freshness

### Correlations
- Strong positive: Alcohol ↔ Quality (ρ = 0.48)
- Strong negative: Volatile Acidity ↔ Quality (ρ = -0.39)
- Density and alcohol are inversely related

---

## Model Performance

Scores on the 20% test set, as printed by `train.py`:

### Regression Model (Random Forest)
- **MAE**: 0.43 (out of 10-point scale)
- **RMSE**: 0.55
- **R²**: 0.53

### Classification Model (Random Forest)
- **Accuracy**: 93% (always answering "Average" scores 87%)
- **Precision**: 0.89
- **Recall**: 0.58
- **F1-Score**: 0.70
- **ROC AUC**: 0.95

These scores are optimistic. The dataset has 240 duplicate rows, so some wines appear in both the training and test sets. With duplicates removed, the same classifier settings score 89% accuracy and 0.46 F1.

**Model Selection:** Random Forest scored better than Linear/Logistic Regression and Gradient Boosting in the notebook. Its settings were tuned with GridSearchCV.

---

## Known Issues

- **The API and the Streamlit app never rate a wine "Good".** They scale the input before classifying, but `train.py` trains the classifier on unscaled data. The quality score is not affected.
- **The Docker image does not build.** The `Dockerfile` copies `requirements_txt.txt` and `flask_predict_service.py`, which are now `requirements.txt` and `predict.py`.

---

## Installation & Setup

### Prerequisites
- Python 3.11
- Docker (for containerized deployment)

### Option 1: Local Installation

1. **Clone the repository**
```bash
git clone https://github.com/HighviewOne/MLZoomcampProject1.git
cd MLZoomcampProject1
```

2. **Create virtual environment**
```bash
python3.11 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Train the model** (optional, about 30 seconds. The included models were saved with scikit-learn 1.7.1, so they load with a version warning until you retrain)
```bash
python train.py
```

5. **Start the Flask API**
```bash
python predict.py
```

The API will be available at `http://localhost:9696`

### Option 2: Docker Deployment

1. **Build Docker image**
```bash
docker build -t wine-quality-api .
```

2. **Run container**
```bash
docker run -it -p 9696:9696 wine-quality-api
```

3. **Verify it's running**
```bash
curl http://localhost:9696/health
```

---

## API Usage

### Endpoints

#### 1. Health Check
```bash
GET http://localhost:9696/health
```

**Response:**
```json
{
  "status": "healthy",
  "service": "wine-quality-predictor",
  "version": "1.0"
}
```

#### 2. Predict Wine Quality
```bash
POST http://localhost:9696/predict
Content-Type: application/json
```

**Request Body:**
```json
{
  "fixed acidity": 7.4,
  "volatile acidity": 0.7,
  "citric acid": 0.0,
  "residual sugar": 1.9,
  "chlorides": 0.076,
  "free sulfur dioxide": 11.0,
  "total sulfur dioxide": 34.0,
  "density": 0.9978,
  "pH": 3.51,
  "sulphates": 0.56,
  "alcohol": 9.4
}
```

**Response:**
```json
{
  "status": "success",
  "predictions": {
    "quality_score": 5.01,
    "quality_class": "Average Wine (<7)",
    "quality_class_numeric": 0,
    "probabilities": {
      "bad_wine": 0.625,
      "good_wine": 0.375
    },
    "confidence": 62.5
  },
  "input": {...}
}
```

### Testing the API

**Using curl:**
```bash
curl -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  -d '{
    "fixed acidity": 7.4,
    "volatile acidity": 0.7,
    "citric acid": 0.0,
    "residual sugar": 1.9,
    "chlorides": 0.076,
    "free sulfur dioxide": 11.0,
    "total sulfur dioxide": 34.0,
    "density": 0.9978,
    "pH": 3.51,
    "sulphates": 0.56,
    "alcohol": 9.4
  }'
```

**Using Python:**
```python
import requests

wine_data = {
    "fixed acidity": 7.4,
    "volatile acidity": 0.7,
    "citric acid": 0.0,
    "residual sugar": 1.9,
    "chlorides": 0.076,
    "free sulfur dioxide": 11.0,
    "total sulfur dioxide": 34.0,
    "density": 0.9978,
    "pH": 3.51,
    "sulphates": 0.56,
    "alcohol": 9.4
}

response = requests.post('http://localhost:9696/predict', json=wine_data)
print(response.json())
```

**Using test script** (with the API running):
```bash
pip install requests
python test_api.py
```

---

## Reproducibility

### Training from Scratch

1. **Ensure dataset is present:** `winequality-red.csv`

2. **Run training script:**
```bash
python train.py
```

This will:
- Load and preprocess data
- Train models with GridSearchCV
- Save three files:
  - `wine_quality_regressor.pkl`
  - `wine_quality_classifier.pkl`
  - `feature_scaler.pkl`

3. **Start API:**
```bash
python predict.py
```

### Running the Notebook

Open `notebook.ipynb` in Jupyter:
```bash
pip install notebook matplotlib seaborn scipy
jupyter notebook notebook.ipynb
```

The notebook contains:
- Complete EDA with visualizations
- Feature analysis
- Model training and comparison
- Hyperparameter tuning
- Model evaluation

---

## Bonus: Streamlit Web App

An interactive web interface is also provided (not required for ML Zoomcamp, but great for demos!):

```bash
pip install streamlit
streamlit run wine_quality_streamlit.py
```

Access at: `http://localhost:8501`

Features:
- Interactive sliders for all 11 features
- Real-time predictions
- Visual feedback and confidence scores
- Educational tooltips

---

## Deployment (Bonus)

### Local Docker Deployment

See Known Issues first.

**Build and run:**
```bash
docker build -t wine-quality-api .
docker run -it -p 9696:9696 wine-quality-api
```

### Cloud Deployment Options

The service can be deployed to:
- **AWS Elastic Beanstalk**
- **Google Cloud Run**
- **Azure Container Instances**
- **Heroku**

---

## Project Limitations & Future Work

### Current Limitations
1. **Dataset Size**: Only 1,599 samples - more data could improve generalization
2. **Class Imbalance**: Only 13.6% "good" wines - affects classification performance
3. **Geographic Scope**: Dataset from Portuguese wines - may not generalize globally
4. **Quality Subjectivity**: Based on human ratings which vary

### Future Improvements
1. **Feature Engineering**: Polynomial features, interaction terms
2. **Advanced Models**: XGBoost, Neural Networks
3. **Ensemble Methods**: Stacking multiple models
4. **SHAP Values**: For better model interpretability
5. **Real-time Monitoring**: Track model performance in production
6. **Multi-class Classification**: Predict exact quality levels (3-8)

---

## Tech Stack

- **Language**: Python 3.11
- **ML Framework**: Scikit-learn
- **Web Framework**: Flask
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **Deployment**: Docker
- **Version Control**: Git

---

## Model Files

Three pickle files are included:
1. **wine_quality_regressor.pkl** (6.9 MB) - Random Forest Regressor
2. **wine_quality_classifier.pkl** (1.5 MB) - Random Forest Classifier
3. **feature_scaler.pkl** (1.3 KB) - StandardScaler for features

---

## Troubleshooting

### Common Issues & Solutions

#### **Issue 1: ModuleNotFoundError when running scripts**

**Error:**
```
ModuleNotFoundError: No module named 'pandas'
```

**Solution:**
```bash
# Make sure virtual environment is activated
source venv/bin/activate

# Verify you see (venv) in your prompt
# Then run your script
python train.py
```

#### **Issue 2: Python 3.12 compatibility errors during pip install**

**Error:**
```
AttributeError: module 'pkgutil' has no attribute 'ImpImporter'
```

**Solution:**
```bash
# Option 1: Install setuptools first
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

# Option 2: Use Python 3.11 (recommended)
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

#### **Issue 3: Docker port already in use**

**Error:**
```
Error starting userland proxy: listen tcp4 0.0.0.0:9696: bind: address already in use
```

**Solution:**
```bash
# Kill process using port 9696
lsof -ti:9696 | xargs kill -9

# Or use a different port
docker run -it --rm -p 8080:9696 wine-quality-api
# Then test on: http://localhost:8080
```

#### **Issue 4: Docker build fails - missing .pkl files**

**Error:**
```
COPY failed: file not found in build context
```

**Solution:**
```bash
# Train models first to generate .pkl files
source venv/bin/activate
python train.py

# Verify files exist
ls *.pkl

# Then build Docker image
docker build -t wine-quality-api .
```

#### **Issue 5: API returns 404 Not Found**

**Error:**
```
404 Not Found - The requested URL was not found on the server
```

**Solution:**
```bash
# Use correct endpoint: /predict (not /flask_predict_service)
curl -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  -d '{...}'

# Available endpoints:
# GET  /         - API documentation
# GET  /health   - Health check
# POST /predict  - Prediction endpoint
```

#### **Issue 6: CSV parsing error**

**Error:**
```
ParserError: Error tokenizing data
```

**Solution:**
```python
# The CSV uses semicolons as delimiters
df = pd.read_csv('winequality-red.csv', sep=';')  # Not comma!
```

#### **Issue 7: Feature names mismatch**

**Error:**
```
ValueError: The feature names should match those that were passed during fit
```

**Solution:**
```python
# Ensure features are in correct order and use exact column names:
feature_names = [
    'fixed acidity', 'volatile acidity', 'citric acid',
    'residual sugar', 'chlorides', 'free sulfur dioxide',
    'total sulfur dioxide', 'density', 'pH',
    'sulphates', 'alcohol'
]
input_df = input_df[feature_names]  # Reorder if needed
```

#### **Issue 8: Docker daemon not running**

**Error:**
```
Cannot connect to the Docker daemon
```

**Solution:**
```bash
# Start Docker service
sudo systemctl start docker

# Or on Mac/Windows: Start Docker Desktop application

# Verify Docker is running
docker --version
docker ps
```

---

## Author

**Michael Altamirano**
- GitHub: [@HighviewOne](https://github.com/HighviewOne)

---

## Acknowledgments

- **Dataset**: UCI Machine Learning Repository
- **Course**: ML Zoomcamp by DataTalks.Club
- **Instructor**: Alexey Grigorev
- **Community**: DataTalks.Club Slack community

---

## License

This project is for educational purposes as part of ML Zoomcamp.

---

## ML Zoomcamp Project Checklist

- [x] Problem description with context
- [x] Dataset included and documented
- [x] Complete EDA in notebook
- [x] Multiple models trained and compared
- [x] Hyperparameter tuning performed
- [x] `train.py` script for model training
- [x] `predict.py` script with Flask API
- [x] Dependencies listed in `requirements.txt`
- [x] Dockerfile for containerization
- [x] API endpoints tested and documented
- [x] Reproducible from scratch
- [x] README with clear instructions
- [x] Troubleshooting section added
