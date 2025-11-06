# Setup
conda env create -f env.yml
pip install -e .

```python
# Use everywhere in the folders
from projname.utils import load_data
load_data()
```

# Experiment Tracking

Full reproducibility requires tracking 3 things:
1. **Code** - Git commit hash (model architecture, training logic)
2. **Data** - DVC file hashes (dataset versions)
3. **Hyperparameters** - YAML files (batch size, learning rate, etc.)

MLflow automatically logs all three when using `MLflowTracker`.

## Configuration Usage

```python
from projname.config import Config

# Load config from YAML (only way to instantiate)
config = Config.from_yaml('experiments/default.yml')

# Access configuration
print(config.model.architecture)  # 'supernewarchitecture'
print(config.training.batch_size)  # 64
print(config.data_dir)              # Path to data/
```

## Workflow Examples

### Workflow 1: Code or Data Changes (Requires Commits)

When you modify model architecture, training logic, or update datasets:

```bash
# 1. Make code changes
vim src/projname/train.py  # Change model architecture

# 2. Update data (if needed)
# Process new data and add to DVC
python scripts/process_data.py
dvc add data/train.csv

# 3. Commit DVC changes FIRST (this updates .dvc files)
git add data/train.csv.dvc data/.gitignore
git commit -m "Update training dataset with new samples"

# 4. Commit code changes
git add src/projname/train.py
git commit -m "Add batch normalization to model architecture"

# 5. Run experiment
python train.py --config experiments/default.yml
```

**Why this order?**
- DVC commit first → updates `.dvc` files with new hashes
- Code commit second → includes both code + updated `.dvc` files
- MLflow logs clean git commit → fully reproducible

### Workflow 2: Hyperparameter Exploration (No Commits Needed)

When only tuning hyperparameters (batch size, learning rate, etc.):

```bash
# 1. Edit or create new YAML config
cp experiments/default.yml experiments/large_batch.yml
vim experiments/large_batch.yml  # Change batch_size: 64 → 128

# 2. Run experiment directly (no git commit needed!)
python train.py --config experiments/large_batch.yml

# 3. Try different hyperparameters
vim experiments/large_batch.yml  # Change learning_rate: 0.001 → 0.0001
python train.py --config experiments/large_batch.yml
```

**Why no commits?**
- Hyperparameters are logged explicitly to MLflow params
- Git commit stays clean (only code changes)
- YAML files can be committed later when you find good configs

## MLflow Logging

```python
import mlflow
from projname.config import Config
from projname.tracker import MLflowTracker

config = Config.from_yaml('experiments/default.yml')
tracker = MLflowTracker()

with mlflow.start_run():
    # Log everything for reproducibility
    tracker.log_experiment(
        mlflow,
        config,
        dvc_files=['data/train.csv.dvc', 'data/test.csv.dvc']
    )

    # Your training code
    model = train_model(config)

    # Log metrics and model
    mlflow.log_metric('accuracy', 0.95)
    mlflow.pytorch.log_model(model, "model")
```

**What gets logged:**
- **Git commit hash** → TAGS (code version)
- **DVC hashes** → TAGS (data version)
- **Hyperparameters** → PARAMS (model/training config)
- **Metrics** → METRICS (accuracy, loss, etc.)
- **Model artifacts** → ARTIFACTS (trained model)


