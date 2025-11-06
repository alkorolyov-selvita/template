import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import yaml
from dotenv import load_dotenv

from projname.utils import get_project_root

load_dotenv()


@dataclass
class ModelConfig:
    """Model settings - must be loaded from YAML"""
    architecture: str
    num_layers: int
    dropout: float

@dataclass
class TrainingConfig:
    """Training hyperparameters - must be loaded from YAML"""
    epochs: int
    batch_size: int
    learning_rate: float
    optimizer: str


@dataclass
class Config:
    """
    Main configuration for experiments.

    Must be instantiated from YAML file using Config.from_yaml('path/to/config.yml')
    This ensures hyperparameters are version-controlled separately from code.
    """

    # Hyperparameters (must come from YAML) - required fields first
    model: ModelConfig
    training: TrainingConfig

    # Environment (managed by code) - optional fields with defaults
    project_root: Path = field(default_factory=get_project_root)
    mlflow_tracking_uri: Optional[str] = field(
        default_factory=lambda: os.getenv('MLFLOW_TRACKING_URI')
    )

    @property
    def data_dir(self) -> Path:
        """Data directory path"""
        return self.project_root / 'data'

    @property
    def models_dir(self) -> Path:
        """Models directory path"""
        return self.project_root / 'models'

    def flatten_params(self) -> Dict[str, Any]:
        """
        Flatten nested config for MLflow logging.

        Returns:
            dict: Flattened parameters like {'model.architecture': '...'}
        """
        params = {}
        for section in ['model', 'training']:
            for key, value in vars(getattr(self, section)).items():
                params[f"{section}.{key}"] = value
        return params

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'Config':
        """
        Load config from YAML file (primary way to instantiate Config).

        Args:
            yaml_path: Path to YAML file (relative to project root or absolute)
                      Example: 'experiments/default.yml' or 'experiments/exp001.yml'

        Returns:
            Config instance with values from YAML

        Example YAML (experiments/default.yml):
            model:
              architecture: resnet50
              num_layers: 5
              dropout: 0.3
            training:
              epochs: 50
              batch_size: 32
              learning_rate: 0.001
              optimizer: Adam
        """
        project_root = get_project_root()
        yaml_file = Path(yaml_path)

        # Handle relative paths
        if not yaml_file.is_absolute():
            yaml_file = project_root / yaml_file

        # Load YAML
        with open(yaml_file, 'r') as f:
            data = yaml.safe_load(f)

        # Create nested configs with overrides
        model_config = ModelConfig(**data.get('model', {}))
        training_config = TrainingConfig(**data.get('training', {}))

        # Create Config instance
        return cls(
            model=model_config,
            training=training_config
        )
