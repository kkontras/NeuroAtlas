"""HomePAP lab-full benchmark adapter (thin subclass of PhysioExBenchmarkDataModule)."""
from .physioex_base import PhysioExBenchmarkDataModule


class HPAPLabFullBenchmarkDataModule(PhysioExBenchmarkDataModule):
    DATASET_NAME = "hpap_lab_full"
    PHYSIOEX_CLASS = "neuroatlas.extensions.datasets.physioex.datasets.hpap.HPAPDataset"
    # Two EEG slots (C4, C3), the channels the HomePAP channel map uses. The
    # lab recordings carry no other EEG, so further slots had nothing to hold.
    EEG_CHANNELS = ["EEG", "EEG"]
    # Empty map: _strip_to_standard resolves the two slots to C4 and C3
    CHANNEL_MAP = {}
    DATASET_KWARGS = {"subset": "lab-full"}
    # Brain age: age at the baseline visit; homepap-lab-full-1600001 is
    # nsrrid 1600001.
    AGE_TABLE = "homepap-baseline-dataset-*.csv"
    AGE_ID_COLUMN = "nsrrid"
    AGE_COLUMN = "age"
