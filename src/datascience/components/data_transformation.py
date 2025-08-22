import os
from src.datascience import logger
from src.datascience.entity.config_entity import DataTransformationConfig
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import ADASYN
from sklearn.preprocessing import StandardScaler
import pickle

class DataTransformation:
    def __init__(self, config: DataTransformationConfig):
        self.config = config

    
    ## Note: You can add different data transformation techniques such as Scaler, PCA and all
    
    def transform(self):
        try:
            # 📂 Load Data
            df = pd.read_csv(self.config.data_path)

            # 🎯 Encode Target
            le = LabelEncoder()
            df['Attack'] = le.fit_transform(df['Attack'])
            
            meta_cols = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR', 'L4_SRC_PORT', 'L4_DST_PORT']
            meta_data = df[meta_cols].copy()
            meta_data.to_csv(r'artifacts/graph_data/graphdata.csv', index=False)
            # ❌ Drop Unused Columns
            df.drop(columns=['Label', 'IPV4_SRC_ADDR', 'IPV4_DST_ADDR'], inplace=True)

            # 🧮 Feature Engineering
            df['bytes_ratio'] = df['IN_BYTES'] / (df['OUT_BYTES'] + 1)
            df['pkt_ratio'] = df['IN_PKTS'] / (df['OUT_PKTS'] + 1)
            df['flow_efficiency'] = (df['IN_BYTES'] + df['OUT_BYTES']) / (df['FLOW_DURATION_MILLISECONDS'] + 1)

            # 🔢 Normalize
            scaler = StandardScaler()
            scale_cols = ['IN_BYTES', 'OUT_BYTES', 'IN_PKTS', 'OUT_PKTS', 'FLOW_DURATION_MILLISECONDS']
            df[scale_cols] = scaler.fit_transform(df[scale_cols])

            df.to_csv(self.config.transformed_data_path, index=False)
            logger.info("Transformed data saved at: {}".format(self.config.transformed_data_path))
            #save label encoder
            with open('artifacts/data_transformation/label_encoder.pkl', 'wb') as f:
                import pickle
                pickle.dump(le, f)
                    
        except Exception as e:
            logger.exception(f"Error occurred during data transformation: {e}")
            raise e


        logger.info("transofmation completed and data saved at: {}".format(self.config.transformed_data_path))
        