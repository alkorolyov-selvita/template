"""
MLflow experiment tracker with full reproducibility support.

Reproducibility requires 3 things:
1. Code version (git commit)
2. Data version (DVC hashes)
3. Config (hyperparameters)
"""

import yaml
import subprocess
from typing import Optional, Dict, List

from projname.utils import get_project_root


def get_git_info() -> Dict[str, str]:
    """
    Get git commit hash.

    Note: Hyperparameters are logged separately to MLflow params,
    so changes to config.py/yaml don't affect reproducibility.
    Only code changes (model architecture, training logic) need commits.

    Returns:
        dict: {'git_commit': '...'}
    """
    project_root = get_project_root()
    git_info = {}

    try:
        # Get commit hash
        result = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=True
        )
        git_info['git_commit'] = result.stdout.strip()

    except subprocess.CalledProcessError as e:
        git_info['git_error'] = f"Failed: {e}"
    except FileNotFoundError:
        git_info['git_error'] = "Git not found"

    return git_info


def get_dvc_info(dvc_files: List[str]) -> Dict[str, str]:
    """
    Get DVC hashes for specified .dvc files.

    Args:
        dvc_files: List of .dvc file paths relative to project root
                   Example: ['data/train.csv.dvc', 'data/test.csv.dvc']

    Returns:
        dict: {'dvc_data_train_csv_md5': '...', 'dvc_data_test_csv_md5': '...'}
    """
    project_root = get_project_root()
    dvc_info = {}

    for dvc_file in dvc_files:
        dvc_path = project_root / dvc_file

        if not dvc_path.exists():
            dvc_info[f'{dvc_file}_error'] = 'Not found'
            continue

        try:
            with open(dvc_path, 'r') as f:
                dvc_data = yaml.safe_load(f)

            if 'outs' in dvc_data and len(dvc_data['outs']) > 0:
                out = dvc_data['outs'][0]

                # Get MD5 hash
                if 'md5' in out:
                    # Sanitize key: data/train.csv.dvc -> dvc_data_train_csv_md5
                    key_name = dvc_file.replace('/', '_').replace('.dvc', '')
                    dvc_info[f'dvc_{key_name}_md5'] = out['md5']

                # Optional: track size
                if 'size' in out:
                    key_name = dvc_file.replace('/', '_').replace('.dvc', '')
                    dvc_info[f'dvc_{key_name}_size'] = str(out['size'])

        except Exception as e:
            dvc_info[f'{dvc_file}_error'] = str(e)

    return dvc_info


class MLflowTracker:
    """
    MLflow experiment tracker with git/dvc/config logging.

    Usage:
        import mlflow
        from projname.config import Config
        from projname.mlflow_tracker import MLflowTracker

        config = Config()
        tracker = MLflowTracker()

        with mlflow.start_run():
            tracker.log_experiment(
                mlflow,
                config,
                dvc_files=['data/train.csv.dvc']
            )
            # ... training code ...
            mlflow.log_metric('accuracy', 0.95)
    """

    def log_experiment(
        self,
        mlflow_module,
        config,
        dvc_files: List[str] = None,
        extra_tags: Optional[Dict[str, str]] = None
    ):
        """
        Log experiment to MLflow with full reproducibility info.

        Args:
            mlflow_module: The mlflow module (import mlflow)
            config: Config object with flatten_params() method
            dvc_files: List of .dvc files, e.g. ['data/train.csv.dvc']
            extra_tags: Additional tags, e.g. {'experiment': 'baseline_v1'}

        What gets logged:
            - Hyperparameters → PARAMS
            - Git commit/dirty → TAGS
            - DVC hashes → TAGS
            - Extra tags → TAGS
        """
        # 1. Log hyperparameters as PARAMS
        params = config.flatten_params()
        mlflow_module.log_params(params)

        # 2. Log git info as TAGS
        git_info = get_git_info()
        for key, value in git_info.items():
            mlflow_module.set_tag(key, value)

        # 3. Log DVC info as TAGS
        dvc_info = get_dvc_info(dvc_files)
        for key, value in dvc_info.items():
            mlflow_module.set_tag(key, value)

        # 4. Log extra tags
        if extra_tags:
            for key, value in extra_tags.items():
                mlflow_module.set_tag(key, value)

        # 5. Print summary
        self._print_summary(params, git_info, dvc_files, dvc_info)

    def _print_summary(self, params, git_info, dvc_files, dvc_info):
        """Print experiment logging summary"""
        print("\n" + "=" * 50)
        print("Experiment Logged to MLflow")
        print("=" * 50)
        print(f"Git commit:   {git_info.get('git_commit', 'N/A')[:8]}")

        if dvc_files:
            print(f"DVC files:    {len(dvc_files)} tracked")
            for dvc_file in dvc_files:
                key_name = dvc_file.replace('/', '_').replace('.dvc', '')
                hash_key = f'dvc_{key_name}_md5'
                if hash_key in dvc_info:
                    print(f"  - {dvc_file}: {dvc_info[hash_key][:8]}...")

        print(f"Params:       {len(params)} logged")
        print("=" * 50 + "\n")
