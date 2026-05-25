"""
data/__init__.py
Public API for the fire spread data pipeline.
"""

# Lazy imports — heavy deps (torch, rasterio, herbie) are only loaded when used.
# This allows importing config and moisture without a full environment.

def __getattr__(name):
    if name == "DataSource":
        from data.base import DataSource
        return DataSource
    if name == "HRRRDataSource":
        from data.hrrr import HRRRDataSource
        return HRRRDataSource
    if name == "StaticLayerSource":
        from data.static import StaticLayerSource
        return StaticLayerSource
    if name == "FIRMSDataSource":
        from data.firms import FIRMSDataSource
        return FIRMSDataSource
    if name == "MODISNDVISource":
        from data.modis_ndvi import MODISNDVISource
        return MODISNDVISource
    if name == "FeatureAssembler":
        from data.assembler import FeatureAssembler
        return FeatureAssembler
    if name == "GOESFDCSource":
        from data.goes import GOESFDCSource
        return GOESFDCSource
    if name == "WFIGSPerimeterSource":
        from data.wfigs import WFIGSPerimeterSource
        return WFIGSPerimeterSource
    raise AttributeError(f"module 'data' has no attribute {name!r}")

__all__ = [
    "DataSource",
    "HRRRDataSource",
    "StaticLayerSource",
    "FIRMSDataSource",
    "MODISNDVISource",
    "FeatureAssembler",
    "GOESFDCSource",
    "WFIGSPerimeterSource",
]