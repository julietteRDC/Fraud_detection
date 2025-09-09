import json
import logging
import os
import pickle
from datetime import datetime
import pandas as pd
import psycopg2
import requests
from psycopg2.extras import execute_values
from airflow import DAG
from airflow.models import Variable
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import PythonOperator
from airflow.providers.amazon.aws.hooks.s3 import S3Hook


# Configuration centralisée
class Config:
    RUN_ID = Variable.get("MLFLOW_RUN_ID")
    MLFLOW_URI = Variable.get("MLFLOW_URI") 
    POSTGRESQL_URI = Variable.get("POSTGRESQL_URI")
    API_URL = Variable.get("FRAUD_API_URL")
    S3_BUCKET = "fraud-detection-api-airflow"
    MODEL_PATH = '/opt/airflow/data/xgb_model_v2.pkl'
    PREPROCESSOR_PATH = '/opt/airflow/data/preprocessor.pkl'

    # Fonctions utilitaires
    def parse_api_response(response_text):
        """Parse et nettoie la réponse API JSON."""
        clean_text = response_text.strip().strip('"').replace('\\"', '"')
        data = json.loads(clean_text)
        
        if not all(key in data for key in ['data', 'columns']):
            raise ValueError("Clés 'data' et 'columns' manquantes dans la réponse")
        
        return pd.DataFrame(data['data'], columns=data['columns'])

    def generate_filename():
        """Génère un nom de fichier unique."""
        return f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_fraud_detection.json"

    def fetch_and_store_raw_data_s3(**context):
        """Récupère les données de l'API et les stocke en S3."""
        url = 'https://charlestng-real-time-fraud-detection.hf.space/current-transactions'
        
        try:
            response = requests.get(url)
            response.raise_for_status()
            
            df = parse_api_response(response.text)
            filename = generate_filename()
            local_path = f"/tmp/{filename}"
            
            # Sauvegarde locale puis S3
            df.to_json(local_path, orient="records")
            
            s3_hook = S3Hook(aws_conn_id="aws_s3")
            s3_key = f"raw_data/{filename}"
            s3_hook.load_file(local_path, s3_key, Config.S3_BUCKET)
            
            context["task_instance"].xcom_push(key="raw_s3_filename", value=s3_key)
            logging.info(f"Données stockées: {filename}")
            
        except (requests.RequestException, json.JSONDecodeError, ValueError) as e:
            logging.error(f"Erreur fetch_data: {e}")
            raise

    def create_table_schema(cursor):
        """Crée le schéma de table PostgreSQL."""
        cursor.execute("""
            DROP TABLE IF EXISTS fraud_detection;
            CREATE TABLE fraud_detection (
                cc_num BIGINT,
                merchant TEXT,
                category TEXT,
                amt FLOAT,
                first TEXT,
                last TEXT,
                gender TEXT,
                city TEXT,
                state TEXT,
                zip INTEGER,
                city_pop INTEGER,
                job TEXT,
                merch_lat FLOAT,
                merch_long FLOAT,
                is_fraud INTEGER,
                day SMALLINT,
                month SMALLINT,
                year SMALLINT,
                hour SMALLINT,
                minute SMALLINT,
                model_prediction INTEGER,
                PRIMARY KEY (cc_num, merchant, amt, hour, minute)
            );
        """)

    def add_time_features(df):
        """Ajoute les features temporelles au DataFrame."""
        now = datetime.now()
        df['day'] = now.day
        df['month'] = now.month  
        df['year'] = now.year
        df['hour'] = now.hour
        df['minute'] = now.minute
        df['model_prediction'] = None
        return df

    def cleaning_and_store_neondb(**context):
        """Nettoie les données et les stocke en PostgreSQL."""
        conn = None
        cursor = None
        
        try:
            # Connexion DB
            conn = psycopg2.connect(Config.POSTGRESQL_URI)
            cursor = conn.cursor()
            
            create_table_schema(cursor)
            conn.commit()
            
            # Récupération des données S3
            s3_key = context["task_instance"].xcom_pull(
                key="raw_s3_filename", 
                task_ids='fetch_and_store_raw_data_s3'
            )
            s3_hook = S3Hook(aws_conn_id="aws_s3")
            local_path = s3_hook.download_file(s3_key, Config.S3_BUCKET, "/tmp")
            
            with open(local_path, 'r') as f:
                raw_data = json.load(f)
            
            # Conversion DataFrame
            df = pd.DataFrame(raw_data) if isinstance(raw_data, list) else parse_api_response(json.dumps(raw_data))
            df = add_time_features(df)
            
            # Colonnes requises
            required_columns = [
                'cc_num', 'merchant', 'category', 'amt', 'first', 'last', 'gender',
                'city', 'state', 'zip', 'city_pop', 'job', 'merch_lat', 'merch_long',
                'is_fraud', 'day', 'month', 'year', 'hour', 'minute', 'model_prediction'
            ]
            
            missing_cols = [col for col in required_columns if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Colonnes manquantes: {missing_cols}")
            
            # Insertion
            execute_values(
                cursor,
                """INSERT INTO fraud_detection ({}) VALUES %s""".format(','.join(required_columns)),
                df[required_columns].values.tolist(),
                page_size=100
            )
            conn.commit()
            logging.info(f"Insertion réussie: {len(df)} lignes")
            
        except Exception as e:
            logging.error(f"Erreur cleaning_and_store: {e}")
            if conn:
                conn.rollback()
            raise
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

    def load_models():
        """Charge le modèle et le préprocesseur."""
        for path in [Config.MODEL_PATH, Config.PREPROCESSOR_PATH]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Fichier introuvable: {path}")
        
        with open(Config.MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(Config.PREPROCESSOR_PATH, 'rb') as f:
            preprocessor = pickle.load(f)
        
        return model, preprocessor

    def get_latest_transaction(cursor):
        """Récupère la dernière transaction sans prédiction."""
        cursor.execute("""
            SELECT cc_num, merchant, category, amt, gender, city_pop,
                merch_lat, merch_long, day, month, year, hour, minute
            FROM fraud_detection
            WHERE model_prediction IS NULL
            ORDER BY year DESC, month DESC, day DESC, hour DESC, minute DESC
            LIMIT 1
        """)
        return cursor.fetchone()

    def prepare_features(transaction, preprocessor):
        """Prépare les features pour la prédiction."""
        columns = ['cc_num', 'merchant', 'category', 'amt', 'gender', 'city_pop',
                'merch_lat', 'merch_long', 'day', 'month', 'year', 'hour', 'minute']
        
        features = pd.DataFrame([transaction], columns=columns)
        features_pred = features.drop(columns=['cc_num']).copy()
        
        # Alignement avec le préprocesseur
        expected_columns = list(preprocessor.feature_names_in_)
        missing_cols = set(expected_columns) - set(features_pred.columns)
        
        categorical_defaults = ['merchant', 'category', 'gender', 'first', 'last', 'job', 'city', 'state']
        
        for col in missing_cols:
            features_pred[col] = "unknown" if col in categorical_defaults else 0
        
        features_pred = features_pred.reindex(columns=expected_columns)
        
        # Correction des types
        for col in categorical_defaults:
            if col in features_pred.columns:
                features_pred[col] = features_pred[col].astype(str).fillna("unknown")
        
        numeric_cols = [col for col in expected_columns if col not in categorical_defaults]
        for col in numeric_cols:
            if col in features_pred.columns:
                features_pred[col] = pd.to_numeric(features_pred[col], errors='coerce').fillna(0).astype(float)
        
        return features_pred, features

    def load_model_and_predict():
        """Charge le modèle et effectue une prédiction."""
        try:
            model, preprocessor = load_models()
            logging.info("Modèles chargés avec succès")
            
            with psycopg2.connect(Config.POSTGRESQL_URI) as conn:
                with conn.cursor() as cursor:
                    transaction = get_latest_transaction(cursor)
                    
                    if not transaction:
                        logging.info("Aucune nouvelle transaction à prédire")
                        return
                    
                    features_pred, features = prepare_features(transaction, preprocessor)
                    
                    # Prédiction
                    features_transformed = preprocessor.transform(features_pred)
                    prediction = model.predict(features_transformed)[0]
                    is_fraud = int(prediction >= 0.5)
                    
                    # Mise à jour DB
                    cursor.execute("""
                        UPDATE fraud_detection
                        SET model_prediction = %s
                        WHERE cc_num = %s AND merchant = %s AND amt = %s
                        AND hour = %s AND minute = %s
                    """, (is_fraud, transaction[0], transaction[1], transaction[3], 
                        transaction[-2], transaction[-1]))
                    
                    conn.commit()
                    logging.info(f"Prédiction: {'FRAUDE' if is_fraud else 'NORMAL'}")
                    
        except Exception as e:
            logging.error(f"Erreur load_model_and_predict: {e}")
            raise

    # DAG Definition
    default_args = {
        "owner": "airflow",
        "start_date": datetime(2025, 3, 24),
        "catchup": False,
    }

    with DAG(
        "fraud_detection_pipeline",
        default_args=default_args,
        schedule_interval="*/5 * * * *",
    ) as dag:

        start = EmptyOperator(task_id="start")
        
        fetch_data = PythonOperator(
            task_id='fetch_and_store_raw_data_s3',
            python_callable=fetch_and_store_raw_data_s3,
            provide_context=True,
        )
        
        clean_data = PythonOperator(
            task_id='cleaning_and_store_neondb', 
            python_callable=cleaning_and_store_neondb,
            provide_context=True,
        )
        
        predict = PythonOperator(
            task_id='load_and_predict',
            python_callable=load_model_and_predict,
        )
        
        end = EmptyOperator(task_id="end")
        
        start >> fetch_data >> clean_data >> predict >> end