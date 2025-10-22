"""
check_setup.py
Quick script to verify environment and dependencies are properly configured.
"""

import sys


def check_python_version():
    """Verify Python version is 3.9 or higher."""
    version = sys.version_info
    print(f"🐍 Python Version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major >= 3 and version.minor >= 9:
        print("   ✅ Python version is compatible\n")
        return True
    else:
        print("   ❌ Python 3.9+ required\n")
        return False


def check_dependencies():
    """Check if required packages are installed."""
    print("📦 Checking Dependencies:")
    
    required = {
        'torch': 'PyTorch',
        'transformers': 'Hugging Face Transformers'
    }
    
    all_installed = True
    
    for package, name in required.items():
        try:
            __import__(package)
            print(f"   ✅ {name} installed")
        except ImportError:
            print(f"   ❌ {name} NOT installed")
            all_installed = False
    
    print()
    return all_installed


def check_disk_space():
    """Estimate if enough disk space for model."""
    import shutil
    
    print("💾 Disk Space Check:")
    try:
        usage = shutil.disk_usage(".")
        free_gb = usage.free / (1024**3)
        print(f"   Free space: {free_gb:.2f} GB")
        
        if free_gb >= 1.0:
            print("   ✅ Sufficient space for model\n")
            return True
        else:
            print("   ⚠️  Low disk space (need ~1GB for model)\n")
            return False
    except Exception as e:
        print(f"   ⚠️  Could not check disk space: {e}\n")
        return True


def check_model_files():
    """Check if required Python files exist."""
    import os
    
    print("📄 Checking Project Files:")
    
    required_files = [
        'model_loader.py',
        'chat_memory.py',
        'interface.py',
        'requirements.txt'
    ]
    
    all_exist = True
    for filename in required_files:
        if os.path.exists(filename):
            print(f"   ✅ {filename}")
        else:
            print(f"   ❌ {filename} MISSING")
            all_exist = False
    
    print()
    return all_exist


def main():
    """Run all setup checks."""
    print("\n" + "="*60)
    print("🔍 Chatbot Setup Verification")
    print("="*60 + "\n")
    
    checks = [
        check_python_version(),
        check_dependencies(),
        check_disk_space(),
        check_model_files()
    ]
    
    print("="*60)
    if all(checks):
        print("✅ ALL CHECKS PASSED!")
        print("You're ready to run the chatbot with: python interface.py")
    else:
        print("⚠️  SOME CHECKS FAILED")
        print("Please fix the issues above before running the chatbot.")
        print("\nTo install dependencies: pip install -r requirements.txt")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()