"""
Simple installation script for Auto Loan Default Risk Prediction Model
"""

import subprocess
import sys
import os

def main():
    print("="*60)
    print("AUTO LOAN RISK PREDICTION - INSTALL REQUIREMENTS")
    print("="*60)
    
    # Check if we're in a virtual environment
    in_venv = hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix)
    
    if in_venv:
        print(f"> Using virtual environment: {sys.prefix}")
    else:
        print("! Warning: Not in a virtual environment")
        print("  Consider creating one with: python -m venv .venv")
    
    print(f"> Using Python: {sys.executable}")
    
    try:
        # Install requirements
        print("\n> Installing requirements...")
        result = subprocess.run([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ], check=True, capture_output=True, text=True)
        
        print("> Requirements installed successfully!")
        
        # List installed packages
        print("\n> Verifying installation...")
        result = subprocess.run([
            sys.executable, "-m", "pip", "list"
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            package_count = len([line for line in lines[2:] if line.strip()])  # Skip header lines
            print(f"  {package_count} packages installed")
        
        print("\n" + "="*60)
        print("INSTALLATION COMPLETED!")
        print("="*60)
        
        print("\nNext steps:")
        print("1. Run the demo:")
        print("   python run_demo.py")
        print("\n2. Or run the full application:")
        print("   python main.py --mode full")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\nX Error installing requirements: {e}")
        if e.stderr:
            print(f"Error details: {e.stderr}")
        return False

if __name__ == "__main__":
    success = main()
    if not success:
        print("\nX Installation failed. Please check the errors above.")
        sys.exit(1)