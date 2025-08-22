import pandas as pd
import os
from pathlib import Path
from src.datascience import logger
import joblib
from src.datascience.entity.config_entity import ModelTrainerConfig
from sklearn.model_selection import train_test_split
import pickle
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import ADASYN
from xgboost import XGBClassifier
from autogluon.tabular import TabularPredictor
import numpy as np
# ...existing code...
class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig):
        self.config = config

    def split_and_train(self):
        # logger.info("spltting and Training the model")
        # df = pd.read_csv(self.config.data_path)
        # # Use the correct column name and drop NaNs
        # X = df.drop(columns=['Attack'])
        # y = df['Attack']

        # # ✂ Train-Test Split
        # X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
        # #save train and test data
        # # xtarin, yatain to train_data_path
        # train_data = pd.DataFrame(X_train, columns=X.columns)
        # train_data['Attack'] = y_train
        # train_data.to_csv(self.config.train_data_path, index=False)
        # logger.info(f"Train data saved at {self.config.train_data_path}")
        # # xtest, ytest to test_data_path
        # test_data = pd.DataFrame(X_test, columns=X.columns)
        # test_data['Attack'] = y_test
        # test_data.to_csv(self.config.test_data_path, index=False)
        # logger.info(f"Test data saved at {self.config.test_data_path}")
        # # ⚖ ADASYN Oversampling
        # adasyn = ADASYN(random_state=42)
        # X_resampled, y_resampled = adasyn.fit_resample(X_train, y_train)
        # #saving the resampled data
        # resampled_data = pd.DataFrame(X_resampled, columns=X.columns)
        # resampled_data['Attack'] = y_resampled
        # #make dir artifacts/model_trainer/resampled_data
        # os.makedirs('artifacts/model_trainer/resampled_data', exist_ok=True)
        # resampled_data.to_csv('artifacts/model_trainer/resampled_data/resampled_data.csv', index=False)
        # logger.info("Resampled data saved at artifacts/model_trainer/resampled_data/resampled_data.csv")
        # logger.info("Training the model")
        # # ⚖ Class weights for LGBM
        # class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_resampled), y=y_resampled)
        # class_weight_dict = dict(zip(np.unique(y_resampled), class_weights))

        # # 🔮 Base Model 1: XGBoost
        # xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
        #                     objective='multi:softprob', num_class=num_classes, use_label_encoder=False,
        #                     eval_metric='mlogloss', random_state=42)
        # xgb.fit(X_resampled, y_resampled)
        # xgb_train = xgb.predict_proba(X_train)
        # xgb_test = xgb.predict_proba(X_test)

        # # 🔮 Base Model 2: LightGBM
        # lgbm = LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
        #                     class_weight=class_weight_dict, random_state=42)
        # lgbm.fit(X_resampled, y_resampled)
        # lgbm_train = lgbm.predict_proba(X_train)
        # lgbm_test = lgbm.predict_proba(X_test)

        # # 🔮 Base Model 3: AutoGluon
        # ag_train_df = X_train.copy()
        # ag_train_df['Attack'] = y_train
        # ag_predictor = TabularPredictor(label='Attack', verbosity=0).fit(ag_train_df, presets='best_quality', time_limit=3600)
        # ag_train = ag_predictor.predict_proba(X_train).values
        # ag_test = ag_predictor.predict_proba(X_test).values

        # # 🔗 Stacking: Combine base model predictions (Level-0)
        # stacked_train = np.hstack((xgb_train, lgbm_train, ag_train))
        # stacked_test = np.hstack((xgb_test, lgbm_test, ag_test))
        # xgb_model = XGBClassifier(
        #     n_estimators=250,
        #     max_depth=6,
        #     learning_rate=0.05,
        #     objective='multi:softprob',
        #     num_class=len(np.unique(y)),
        #     use_label_encoder=False,
        #     eval_metric='mlogloss',
        #     random_state=42
        # )
        # xgb_model.fit(X_resampled, y_resampled)

        # ✅ AutoGluon Training (best_quality for max accuracy)
        X_train,y_train = pd.read_csv(self.config.train_data_path).drop(columns=['Attack']), pd.read_csv(self.config.train_data_path)['Attack']
        ag_train_df = pd.DataFrame(X_train.copy())
        ag_train_df['Attack'] = y_train.values
        from autogluon.tabular import TabularPredictor

        save_dir = "artifacts/model_trainer/models/autogluon_predictor"

        predictor = TabularPredictor(
            label="Attack",
            verbosity=0,
            path=save_dir    # <-- important!
        ).fit(
            train_data=ag_train_df,
            presets="best_quality",
            time_limit=3600
        )

        logger.info(f"AutoGluon predictor saved at {save_dir}")

        
        
        # # Saving XGBoost model
        # os.makedirs(os.path.dirname("artifacts/model_trainer/models/xgb_model.pkl"), exist_ok=True)
        # joblib.dump(xgb_model, "artifacts/model_trainer/models/xgb_model.pkl")
        # logger.info("XGBoost model saved at artifacts/model_trainer/models/xgb_model.pkl")

                                