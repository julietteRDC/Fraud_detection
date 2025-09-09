## Install deps
```bash
brew install libomp
conda create --prefix .conda python=3.10
conda activate ./.conda
python -m pip install -r requirements.txt
```

## Create model
Set up the environment:
- Copy fraudTest.csv to `fraud_detection/`
- Set up the envvars:
```bash
cd fraud_detection
cat <<EOF > .env
AWS_ACCESS_KEY_ID=your-access-key-id
AWS_SECRET_ACCESS_KEY=your-secret-access-key
AWS_DEFAULT_REGION=your-region
S3_BUCKET_NAME=your-bucket-name
EOF
```

Run everything in `model.ipynb`. That should create:
- `preprocessor.pkl`
- `xgb_model_v2.pkl`

Copy files to aiflow data. From the repo root:
```bash
cp fraud_detection/*.pkl airflow/data
```

## Starup Airflow

1. Add AIRFLOW_UID env variable in .env file.

```bash
cd airflow
echo -e "AIRFLOW_UID=$(id -u)" > .env
```

2. Start the Airflow services:

```bash
docker compose up airflow-init
docker-compose up --build
```

4. Access Airflow web interface:

````
http://localhost:8080
Username: airflow
Password: airflow



current-transactions
https://huggingface.co/spaces/charlestng/real-time-fraud-detection
https://charlestng-real-time-fraud-detection.hf.space/current-transactions
https://huggingface.co/spaces/charlestng/real-time-fraud-detection/current-transactions
https://julietterdc-ml-rescue.hf.space