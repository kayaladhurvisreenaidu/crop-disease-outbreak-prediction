# Crop Disease Outbreak Prediction 🌾🦠

## Overview
This project aims to **predict the risk of crop disease outbreaks** at a district level in India using historical crop production data, weather, and soil information. By leveraging AI/ML techniques, the system can provide **preventive advisories**, helping farmers make data-driven decisions to protect their crops and optimize yields.

## Key Objectives
- Predict outbreak risk (Low / Medium / High) for multiple crops.
- Use historical district-level crop production, weather, and soil data.
- Enable **preventive actions** before major crop damage occurs.
- Demonstrate ML pipeline for **classification, evaluation, and visualization**.

## Folder Structure
crop-disease-outbreak-prediction/
│
├── src/
│ ├── data/ # Data processing scripts
│ ├── models/ # Trained ML models
│ ├── evaluation/ # Metrics, inference, and visualization scripts
│ └── notebooks/ # Jupyter notebooks for exploration, feature engineering, training, evaluation
│
├── data/
│ ├── raw/ # Original datasets (CSV/ZIP)
│ └── processed/ # Merged and cleaned datasets
│
├── reports/ # Evaluation reports and figures
├── README.md
└── .gitignore

markdown
Copy code

## Data Sources
- **Weather Data** – Kaggle (weather CSV)  
- **Soil Moisture Data** – Mendeley / ISMN repository  
- **Historical Crop Production Data** – [ICRISAT District-Level Production Data](https://www.kaggle.com/datasets/ankanore/district-wise-major-crops-production-in-india)

## ML Pipeline
1. **Data Loading** – Load raw CSV files using `pandas`.  
2. **Preprocessing** – Clean missing values, merge weather, soil, and crop datasets.  
3. **Feature Engineering** – Create interaction features (e.g., temperature × humidity) and seasonal encodings.  
4. **Label Creation** – Aggregate total production and classify outbreak risk (Low / Medium / High).  
5. **Train/Test Split** – Split data for model training and evaluation.  
6. **Model Training** – Decision Tree, Random Forest, and other classifiers.  
7. **Model Evaluation** – Accuracy, precision, recall, F1-score, and confusion matrix visualization.  
8. **Inference & Advisory Engine** – Generate outbreak predictions and preventive recommendations.

## Synthetic Results
| Model             | Accuracy |
|------------------|----------|
| Decision Tree     | 1.00     |
| Random Forest     | 1.00     |
| Logistic Regression | 0.99   |

> ⚠️ **Note:** The extremely high accuracy is due to **synthetic/simplified datasets** used for demonstration. Real-world deployment will require richer, more balanced data and additional features.

**Confusion Matrix Example (Random Forest)**

[[High: 844 Medium: 0 Low: 0]
[High: 0 Medium: 820 Low: 0]
[High: 0 Medium: 0 Low: 820]]

markdown
Copy code

## Limitations
- Dataset is **synthetic/limited**; real-world predictions may vary.
- Models are **simple classifiers**; ensemble or deep learning could improve performance.
- Lack of **real-time weather and soil monitoring** data integration.
- **Temporal trends** (multi-year disease progression) are not fully captured.

## How to Run
1. Clone the repo:
```bash
git clone https://github.com/<username>/crop-disease-outbreak-prediction.git
cd crop-disease-outbreak-prediction
Install dependencies:

bash
Copy code
pip install -r requirements.txt
Run preprocessing:

bash
Copy code
python src/data/preprocess.py
Train models:

bash
Copy code
python src/models/train_decision_tree.py
python src/models/train_random_forest.py
Evaluate models:

bash
Copy code
python src/evaluation/model_evaluation.py
Predict using inference:

bash
Copy code
python src/evaluation/inference/predict.py
Future Work
Integrate real-time IoT sensors for soil and weather.

Include pest and disease images for CNN-based hybrid models.

Deploy as a web or mobile advisory platform for farmers.

Credits
Weather dataset: Kaggle

Soil moisture dataset: Mendeley / ISMN

Crop production dataset: ICRISAT District-Level Data

License
This project is for educational and research purposes.
