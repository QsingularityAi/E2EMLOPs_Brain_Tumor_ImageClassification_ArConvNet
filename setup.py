"""
Brain Tumor Classification MLOps Pipeline Setup Script

This script automates the complete setup of the MLOps pipeline including:
- Environment validation
- Directory structure
- Dependencies installation
- Service initialization
"""

import os
import subprocess
import sys
from pathlib import Path

class Colors:
    GREEN = '\033[0;32m'
    YELLOW = '\033[1;33m'
    RED = '\033[0;31m'
    NC = '\033[0m'  # No Color

def print_colored(message, color):
    print(f"{color}{message}{Colors.NC}")

def run_command(command, description):
    """Run a shell command with error handling."""
    print_colored(f"→ {description}...", Colors.YELLOW)
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print_colored(f"✓ {description} completed", Colors.GREEN)
        return result.stdout
    except subprocess.CalledProcessError as e:
        print_colored(f"✗ {description} failed: {e.stderr}", Colors.RED)
        return None

def check_prerequisites():
    """Check if required tools are installed."""
    print_colored("\n=== Checking Prerequisites ===", Colors.GREEN)
    
    required_tools = {
        'python3': 'Python 3.9+',
        'docker': 'Docker',
        'docker-compose': 'Docker Compose',
        'git': 'Git'
    }
    
    missing = []
    for tool, name in required_tools.items():
        if subprocess.run(f"which {tool}", shell=True, capture_output=True).returncode != 0:
            missing.append(name)
            print_colored(f"✗ {name} not found", Colors.RED)
        else:
            print_colored(f"✓ {name} found", Colors.GREEN)
    
    if missing:
        print_colored(f"\nMissing tools: {', '.join(missing)}", Colors.RED)
        print_colored("Please install missing tools and run again.", Colors.YELLOW)
        sys.exit(1)

def create_directories():
    """Create necessary directories."""
    print_colored("\n=== Creating Directories ===", Colors.GREEN)
    
    directories = [
        'models',
        'logs',
        'data/raw',
        'data/processed',
        'data/merged',
        'evaluation_results',
        'outputs'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print_colored(f"✓ Created {directory}/", Colors.GREEN)

def install_dependencies():
    """Install Python dependencies."""
    print_colored("\n=== Installing Dependencies ===", Colors.GREEN)
    
    run_command(
        "pip install -r requirements.txt",
        "Installing Python packages"
    )

def initialize_services():
    """Initialize Docker services."""
    print_colored("\n=== Initializing Services ===", Colors.GREEN)
    
    # Pull Docker images
    run_command(
        "docker-compose pull",
        "Pulling Docker images"
    )
    
    # Start services
    run_command(
        "docker-compose up -d",
        "Starting services"
    )
    
    print_colored("\nWaiting for services to be healthy...", Colors.YELLOW)
    import time
    time.sleep(15)
    
    # Check service status
    run_command(
        "docker-compose ps",
        "Checking service status"
    )

def setup_aws():
    """Setup AWS configuration."""
    print_colored("\n=== AWS Setup (Optional) ===", Colors.GREEN)
    print_colored("To deploy to AWS, ensure you have:", Colors.YELLOW)
    print_colored("1. AWS CLI configured (aws configure)", Colors.YELLOW)
    print_colored("2. ECR repository created", Colors.YELLOW)
    print_colored("3. EKS cluster running", Colors.YELLOW)
    print_colored("4. kubectl configured", Colors.YELLOW)

def print_access_info():
    """Print service access information."""
    print_colored("\n=== Service Access Information ===", Colors.GREEN)
    
    services = {
        "Airflow UI": "http://localhost:8080 (admin/admin)",
        "MLflow UI": "http://localhost:5000",
        "Grafana": "http://localhost:3000 (admin/admin)",
        "Prometheus": "http://localhost:9090",
        "API": "http://localhost:8000"
    }
    
    for service, url in services.items():
        print_colored(f"{service}: {url}", Colors.YELLOW)

def main():
    """Main setup function."""
    print_colored("\n" + "="*60, Colors.GREEN)
    print_colored("Brain Tumor Classification MLOps Pipeline Setup", Colors.GREEN)
    print_colored("="*60 + "\n", Colors.GREEN)
    
    try:
        check_prerequisites()
        create_directories()
        install_dependencies()
        initialize_services()
        setup_aws()
        print_access_info()
        
        print_colored("\n" + "="*60, Colors.GREEN)
        print_colored("✓ Setup Complete!", Colors.GREEN)
        print_colored("="*60 + "\n", Colors.GREEN)
        
        print_colored("Next steps:", Colors.YELLOW)
        print_colored("1. Access Airflow UI and enable the brain_tumor_classification_pipeline DAG", Colors.YELLOW)
        print_colored("2. Configure AWS credentials if deploying to cloud", Colors.YELLOW)
        print_colored("3. Review and update config/config.yaml as needed", Colors.YELLOW)
        
    except KeyboardInterrupt:
        print_colored("\n\nSetup interrupted by user", Colors.YELLOW)
        sys.exit(1)
    except Exception as e:
        print_colored(f"\n\nSetup failed: {e}", Colors.RED)
        sys.exit(1)

if __name__ == "__main__":
    main()
