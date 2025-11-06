from pathlib import Path


def load_data():
    print("Loading data...")
    print("Done")


def get_project_root():
    return Path(__file__).parent.parent.parent
