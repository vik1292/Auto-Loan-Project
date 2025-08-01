"""
Setup script for Auto Loan Default Risk Prediction Model

This script sets up the virtual environment and installs all dependencies.
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n{description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"> {description} completed successfully")
        if result.stdout:
            print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"X Error during {description}")
        print(f"Error: {e}")
        if e.stderr:
            print(f"Stderr: {e.stderr}")
        return False
    return True

def main():
    print("="*60)
    print("AUTO LOAN RISK PREDICTION - SETUP")
    print("="*60)
    
    # Check if Python is available
    try:
        python_version = subprocess.run([sys.executable, "--version"], capture_output=True, text=True, check=True)
        print(f"Using Python: {python_version.stdout.strip()}")
    except subprocess.CalledProcessError:
        print("Error: Python not found")
        return False
    
    # Create virtual environment
    if not os.path.exists(".venv"):
        if not run_command(f"{sys.executable} -m venv .venv", "Creating virtual environment"):
            return False
    else:
        print("\n> Virtual environment already exists")
    
    # Determine pip path based on OS
    if os.name == 'nt':  # Windows
        pip_path = ".venv\\Scripts\\pip"
        python_path = ".venv\\Scripts\\python"
    else:  # Unix/Linux/Mac
        pip_path = ".venv/bin/pip"
        python_path = ".venv/bin/python"
    
    # Upgrade pip
    if not run_command(f"{pip_path} install --upgrade pip", "Upgrading pip"):
        return False
    
    # Install requirements
    if not run_command(f"{pip_path} install -r requirements.txt", "Installing dependencies"):
        return False
    
    # Verify installation
    print("\n" + "="*60)
    print("SETUP COMPLETED SUCCESSFULLY!")
    print("="*60)
    
    print("\nNext steps:")
    print("1. Activate the virtual environment:")
    if os.name == 'nt':  # Windows
        print("   .venv\\Scripts\\activate")
    else:  # Unix/Linux/Mac
        print("   source .venv/bin/activate")
    
    print("\n2. Run the demo:")
    print("   python run_demo.py")
    
    print("\n3. Or run the full application:")
    print("   python main.py --mode full")
    
    print("\nInstalled packages:")
    try:
        result = subprocess.run([pip_path, "list"], capture_output=True, text=True, check=True)
        package_count = len([line for line in result.stdout.split('\n') if line.strip() and not line.startswith('Package')])
        print(f"   {package_count} packages installed successfully")
    except subprocess.CalledProcessError:
        print("   Could not list packages")
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        print("\nX Setup failed. Please check the errors above.")
        sys.exit(1)
    else:
        print("\n> Setup completed successfully!")