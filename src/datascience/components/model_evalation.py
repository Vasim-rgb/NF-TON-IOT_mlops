import pandas as pd
import os
from src.datascience import logger
import joblib
import numpy as np
import mlflow
import joblib
import random
import os,dagshub
from src.datascience.entity.config_entity import ModelEvaluationConfig
import pickle
from sklearn.metrics import classification_report
import json
from sklearn.metrics import accuracy_score
from autogluon.tabular import TabularPredictor
import mlflow
class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig):
        self.config = config
        os.environ['MLFLOW_TRACKING_URI']="https://dagshub.com/Vasim-rgb/NF-TON-IOT_mlops.mlflow"
        os.environ['MLFLOW_TRACKING_USERNAME']="Vasim-rgb"
        os.environ["MLFLOW_TRACKING_PASSWORD"]="900abb7ecb44670bdc1d47d32ab703650e254e3f"
    def Evaluate(self):
        logger.info("evaluating the model")
       
        dagshub.init(
        repo_owner='vasim-rgb',
        repo_name='NF-TON-IOT_mlops',
        mlflow=True
    )
# Loading XGBoost model
        xgb_model = joblib.load("artifacts/model_trainer/models/xgb_model.pkl")
        logger.info("XGBoost model loaded from artifacts/model_trainer/models/xgb_model.pkl")

        # Loading AutoGluon predictor
        predictor = TabularPredictor.load(r"AutogluonModels/ag-20250822_094124")
        logger.info("AutoGluon predictor loaded from artifacts/model_trainer/models/autogluon_predictor.pkl")
        #load label encoder
        with open('artifacts/data_transformation/label_encoder.pkl', 'rb') as f:
            le = pickle.load(f)
        
        # Load test data
        df=pd.read_csv(self.config.test_data_path)
        logger.info(f"Test data loaded from {self.config.test_data_path}")
        x_test = df.drop(columns=['Attack'])
        y_test = df['Attack']
        # Predict on test data
            # 🔮 Predict Probabilities (for Stacking)
        xgb_pred_proba = xgb_model.predict_proba(x_test)
        ag_pred_proba = predictor.predict_proba(x_test).values

        # 🧠 Ensemble via Soft Blending
        final_pred_proba = (xgb_pred_proba + ag_pred_proba) / 2
        final_preds = np.argmax(final_pred_proba, axis=1)

        # 🧾 Evaluation
        print("✅ Classification Report (XGBoost + AutoGluon Stacked):")
        print(classification_report(y_test, final_preds, target_names=le.classes_))
        print("🎯 Final Accuracy:", accuracy_score(y_test, final_preds))
        accuracy = accuracy_score(y_test, final_preds)
        report = classification_report(y_test, final_preds, target_names=le.classes_, output_dict=True)
        mlflow.set_tracking_uri("https://dagshub.com/Vasim-rgb/NF-TON-IOT_mlops.mlflow")
        mlflow.set_experiment("NF-TON-IOT_mlops_experiment")
        with mlflow.start_run():
            #mlflow.log_param("model_name", type().__name__)
            mlflow.log_metric("accuracy", accuracy)
            # Log classification report metrics
            for label, scores in report.items():
                if isinstance(scores, dict):
                    for metric_name, value in scores.items():
                        if isinstance(value, (int, float)):
                            mlflow.log_metric(f"{label}_{metric_name}", value)
            # Save classification report as artifact
            os.makedirs(os.path.dirname(self.config.metric_file_name), exist_ok=True)
            with open(self.config.metric_file_name, "w") as f:
                json.dump(report, f)
            mlflow.log_artifact(self.config.metric_file_name)
         