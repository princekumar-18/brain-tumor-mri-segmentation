@dataclass
class PipelineConfig:
    # Portable relative paths for GitHub repositories
    project_root: str = "."
    data_dir: str = "./data/dataset"
    output_dir: str = "./outputs"
    cache_dir: str = "./.monai_cache"
