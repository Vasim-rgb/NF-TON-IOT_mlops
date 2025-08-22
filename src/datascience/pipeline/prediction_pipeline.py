import pandas as pd
import numpy as np
import joblib
import pickle
from sklearn.preprocessing import StandardScaler
from autogluon.tabular import TabularPredictor

class AttackPredictionPipeline:
    def __init__(self):
        # Load pre-trained models
        self.xgb_model = joblib.load("artifacts/model_trainer/models/xgb_model.pkl")
        self.autogluon_model = TabularPredictor.load(r"AutogluonModels/ag-20250822_094124")
        
        # Define columns to scale
        self.scale_cols = ['IN_BYTES', 'OUT_BYTES', 'IN_PKTS', 'OUT_PKTS', 'FLOW_DURATION_MILLISECONDS']
        self.scaler = StandardScaler()

        # If label encoder is ever needed (not for prediction)
        with open('artifacts/data_transformation/label_encoder.pkl', 'rb') as f:
            self.le = pickle.load(f)

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Drop columns we don't need for the ML model
        for col in ['Label', 'IPV4_SRC_ADDR', 'IPV4_DST_ADDR']:
            if col in df.columns:
                df.drop(columns=col, inplace=True)

        # Ensure all numeric fields are converted properly
        numeric_fields = ['L4_SRC_PORT', 'L4_DST_PORT', 'L7_PROTO',
                          'IN_BYTES', 'OUT_BYTES', 'IN_PKTS', 'OUT_PKTS',
                          'TCP_FLAGS', 'FLOW_DURATION_MILLISECONDS']
        for col in numeric_fields:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

        # Handle PROTOCOL separately (convert to code if string)
        if 'PROTOCOL' in df.columns:
            if df['PROTOCOL'].dtype == 'object':
                df['PROTOCOL'] = df['PROTOCOL'].astype('category').cat.codes
            else:
                df['PROTOCOL'] = pd.to_numeric(df['PROTOCOL'], errors='coerce').fillna(0)
        else:
            df['PROTOCOL'] = 0

        # Optional TCP_FLAGS fallback
        if 'TCP_FLAGS' not in df.columns:
            df['TCP_FLAGS'] = 0

        # Feature engineering
        df['bytes_ratio'] = df['IN_BYTES'] / (df['OUT_BYTES'] + 1)
        df['pkt_ratio'] = df['IN_PKTS'] / (df['OUT_PKTS'] + 1)
        df['flow_efficiency'] = (df['IN_BYTES'] + df['OUT_BYTES']) / (df['FLOW_DURATION_MILLISECONDS'] + 1)

        # Scale numeric columns
        df[self.scale_cols] = self.scaler.fit_transform(df[self.scale_cols])

        return df

    def predict(self, raw_df: pd.DataFrame):
        X = self.preprocess(raw_df)

        # XGBoost prediction
        xgb_pred_proba = self.xgb_model.predict_proba(X)

        # AutoGluon prediction (pass raw input)
        ag_pred_proba_df = self.autogluon_model.predict_proba(X)
        ag_pred_proba = ag_pred_proba_df.values

        # Blend predictions
        final_pred_proba = (xgb_pred_proba + ag_pred_proba) / 2.0
        final_preds = np.argmax(final_pred_proba, axis=1)

        return final_preds, final_pred_proba