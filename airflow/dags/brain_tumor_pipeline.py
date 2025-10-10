from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.providers.amazon.aws.hooks.s3 import S3Hook
import sys
import os
import logging

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

logger = logging.getLogger(__name__)

default_args = {
    'owner': 'mlops-team',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
    'execution_timeout': timedelta(hours=6),  # Allow up to 6 hours for long-running tasks like training
}

dag = DAG(
    'brain_tumor_classification_pipeline',
    default_args=default_args,
    description='End-to-end ML pipeline for brain tumor classification',
    schedule='@daily',
    catchup=False,
    tags=['ml', 'classification', 'brain-tumor'],
)

def data_validation(**context):
    """Validate input data quality"""
    import pandas as pd
    from src.data.data_loader import load_dataset
    from src.data.preprocessing import validate_data, get_dataset_statistics, clean_dataset
    from src.utils.logger import setup_logger
    
    logger = setup_logger('data_validation')
    logger.info("Starting data validation...")
    
    # Load configuration
    data_path = os.getenv('DATA_PATH', '/opt/airflow/Brain_Tumor_RAWDataset/train')
    
    # Load dataset
    df = load_dataset(data_path)
    logger.info(f"Loaded {len(df)} samples")
    
    # Get statistics
    stats = get_dataset_statistics(df)
    logger.info(f"Dataset statistics: {stats}")
    
    # Validate data
    is_valid, errors = validate_data(df)
    
    if not is_valid:
        logger.error(f"Data validation failed: {errors}")
        # Clean dataset
        df = clean_dataset(df)
        logger.info(f"Cleaned dataset: {len(df)} samples remaining")
    
    # Save cleaned data
    output_path = '/opt/airflow/processed/cleaned_data.csv'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    
    # Push to XCom
    context['ti'].xcom_push(key='data_path', value=output_path)
    context['ti'].xcom_push(key='num_samples', value=len(df))
    
    logger.info("Data validation completed successfully")
    return output_path

def preprocess_data(**context):
    """Preprocess and augment data"""
    import pandas as pd
    import os
    from src.data.data_loader import merge_images
    from src.utils.logger import setup_logger
    
    logger = setup_logger('data_preprocessing')
    logger.info("Starting data preprocessing...")
    
    # Get cleaned data path from XCom
    data_path = context['ti'].xcom_pull(key='data_path', task_ids='validate_data')
    
    # Load data
    df = pd.read_csv(data_path)
    
    # Create necessary directories
    os.makedirs('/opt/airflow/data/merged', exist_ok=True)
    os.makedirs('/opt/airflow/data/processed', exist_ok=True)
    
    # Data augmentation via synthetic image merging
    df = merge_images(df, num_merges=len(df)//2, output_dir='/opt/airflow/data/merged')
    logger.info(f"Created {len(df)} samples after augmentation")
    
    # Save preprocessed data
    output_path = '/opt/airflow/data/processed/preprocessed_data.csv'
    df.to_csv(output_path, index=False)
    
    # Push to XCom
    context['ti'].xcom_push(key='preprocessed_data_path', value=output_path)
    context['ti'].xcom_push(key='num_samples', value=len(df))
    
    logger.info("Data preprocessing completed successfully")
    return output_path

def train_model(**context):
    """Train the ArConvNet model"""
    import pandas as pd
    import torch
    import mlflow
    from src.model.arconvnet import ArConvNet
    from src.data.data_loader import create_dataloaders
    from src.data.augmentation import get_train_transforms, get_test_transforms
    from src.pipeline.training import train_model as train_fn, TrainingConfig
    from src.utils.logger import setup_logger
    
    logger = setup_logger('training')
    logger.info("Starting model training...")
    
    # Setup MLflow - use HTTP tracking server (no local file writes)
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://mlflow:5000'))
    
    # Create local directories for model artifacts
    os.makedirs('/opt/airflow/models', exist_ok=True)
    os.makedirs('/opt/airflow/logs', exist_ok=True)
    
    # Load preprocessed data
    data_path = context['ti'].xcom_pull(key='preprocessed_data_path', task_ids='preprocess_data')
    df = pd.read_csv(data_path)
    
    # Create data loaders
    train_transform = get_train_transforms()
    test_transform = get_test_transforms()
    
    # Use num_workers=0 in Airflow to avoid daemon process issues
    # Batch size set to 8 for faster training (compromise between speed and memory)
    train_loader, test_loader = create_dataloaders(
        df, 
        train_transform, 
        test_transform,
        batch_size=8,
        num_workers=0  # Must be 0 for Airflow daemon processes
    )
    
    # Initialize model
    model = ArConvNet(num_classes=4)
    
    # Training configuration
    config = TrainingConfig(
        num_epochs=int(os.getenv('NUM_EPOCHS', 2)),  # Reduced to 2 for faster testing
        batch_size=8,
        learning_rate=0.0001,
        model_save_path='/opt/airflow/models'
    )
    
    # Train model
    trained_model, history = train_fn(
        model, 
        train_loader, 
        test_loader, 
        config,
        experiment_name='brain_tumor_classification'
    )
    
    # Save model path to XCom
    model_path = os.path.join(config.model_save_path, 'best_model.pth')
    context['ti'].xcom_push(key='model_path', value=model_path)
    
    logger.info("Model training completed successfully")
    return model_path

def evaluate_model(**context):
    """Evaluate model performance"""
    import pandas as pd
    import torch
    import mlflow
    from src.model.arconvnet import ArConvNet
    from src.data.data_loader import create_dataloaders
    from src.data.augmentation import get_test_transforms
    from src.pipeline.evaluation import evaluate_model as eval_fn
    from src.utils.logger import setup_logger
    
    logger = setup_logger('evaluation')
    logger.info("Starting model evaluation...")
    
    # Load model
    model_path = context['ti'].xcom_pull(key='model_path', task_ids='train_model')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = ArConvNet(num_classes=4)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    
    # Load test data
    data_path = context['ti'].xcom_pull(key='preprocessed_data_path', task_ids='preprocess_data')
    df = pd.read_csv(data_path)
    
    test_transform = get_test_transforms()
    # Use num_workers=0 in Airflow to avoid daemon process issues
    # Batch size set to 8 for faster evaluation
    _, test_loader = create_dataloaders(
        df, 
        test_transform, 
        test_transform,
        batch_size=8,
        num_workers=0  # Must be 0 for Airflow daemon processes
    )
    
    # Evaluate
    metrics = eval_fn(model, test_loader, device, save_dir='/opt/airflow/evaluation')
    
    # Log metrics to MLflow
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://mlflow:5000'))
    with mlflow.start_run():
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(key, value)
    
    # Check if model meets deployment criteria
    min_accuracy = float(os.getenv('MIN_DEPLOYMENT_ACCURACY', 0.85))
    if metrics['accuracy'] >= min_accuracy:
        context['ti'].xcom_push(key='deploy_approved', value=True)
        logger.info(f"Model approved for deployment (accuracy: {metrics['accuracy']:.4f})")
    else:
        context['ti'].xcom_push(key='deploy_approved', value=False)
        logger.warning(f"Model not approved for deployment (accuracy: {metrics['accuracy']:.4f} < {min_accuracy})")
    
    logger.info("Model evaluation completed")
    return metrics

def deploy_model(**context):
    """Deploy model to production"""
    import boto3
    from src.utils.logger import setup_logger
    
    logger = setup_logger('deployment')
    logger.info("Starting model deployment...")
    
    # Check if deployment is approved
    deploy_approved = context['ti'].xcom_pull(key='deploy_approved', task_ids='evaluate_model')
    
    if not deploy_approved:
        logger.warning("Model deployment skipped - evaluation criteria not met")
        return
    
    # Get model path
    model_path = context['ti'].xcom_pull(key='model_path', task_ids='train_model')
    
    # Upload to S3
    s3_bucket = os.getenv('S3_BUCKET', 'brain-tumor-classification-data')
    s3_key = f'models/{datetime.now().strftime("%Y%m%d_%H%M%S")}/best_model.pth'
    
    try:
        s3_client = boto3.client('s3')
        s3_client.upload_file(model_path, s3_bucket, s3_key)
        logger.info(f"Model uploaded to s3://{s3_bucket}/{s3_key}")
        
        # Update model registry
        context['ti'].xcom_push(key='production_model_path', value=f's3://{s3_bucket}/{s3_key}')
        
    except Exception as e:
        logger.error(f"Failed to upload model to S3: {e}")
        raise
    
    logger.info("Model deployment completed successfully")

# Task definitions
validate_data_task = PythonOperator(
    task_id='validate_data',
    python_callable=data_validation,
    dag=dag,
)

preprocess_task = PythonOperator(
    task_id='preprocess_data',
    python_callable=preprocess_data,
    dag=dag,
)

train_task = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    execution_timeout=timedelta(hours=6),  # Training needs more time with large dataset
    dag=dag,
)

evaluate_task = PythonOperator(
    task_id='evaluate_model',
    python_callable=evaluate_model,
    dag=dag,
)

deploy_task = PythonOperator(
    task_id='deploy_model',
    python_callable=deploy_model,
    dag=dag,
)

# Set task dependencies
validate_data_task >> preprocess_task >> train_task >> evaluate_task >> deploy_task
