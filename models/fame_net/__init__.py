"""Shared-pan pipeline adapter for the upstream FAME-Net paper profile."""
from .model import FAMENet


class PanModel(FAMENet):
    def forward(self, lms, _bms, pan):
        return super().forward(lms, pan).hrms


def build():
    return PanModel()
