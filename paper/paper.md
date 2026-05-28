---
title: 'FireSpreadML: A Machine Learning Framework for Autoregressive Wildfire Spread Reconstruction'
tags:
  - Python
  - deep learning
  - wildfire modeling
  - remote sensing
  - satellite occlusion
authors:
  - name: Atharv Sharma
    orcid: 0009-0007-8257-8461
    affiliation: 1
affiliations:
 - name: Independent Researcher
   index: 1
date: 28 May 2026
bibliography: paper.bib
---

# Summary

Wildfires represent a growing global threat, fueled by extreme weather and climate change. Predicting and reconstructing the spread of massive conflagrations requires high-fidelity modeling. `FireSpreadML` is an advanced spatial-temporal deep learning framework designed for autoregressive wildfire spread prediction. Unlike traditional operational fire models, which rely on localized mathematical fire propagation equations, `FireSpreadML` leverages convolutional neural networks (CNNs) and Convolutional Long Short-Term Memory (ConvLSTM) networks to predict fire boundaries. By driving simulations with high-resolution numerical weather prediction models (like the NAM wind vectors), terrain slope, and local fuel density, the framework successfully reconstructs physical conflagrations even when real-time geostationary satellite data fails due to severe smoke occlusion.

# Statement of need

A critical challenge in training and validating satellite-driven wildfire models is the "geostationary smoke occlusion paradox." During massive wildfire events, such as the catastrophic August 8-9, 2023 Maui Wildfires, hurricane-force downslope trade winds can create dense smoke columns. Because infrared heat radiation cannot penetrate thick, high-altitude aerosol and ash columns, geostationary weather satellites (like GOES-18) are often completely blinded and fail to record active fire pixels over the peak conflagration zones. Furthermore, coarse geostationary resolutions (e.g., 2 km per pixel) prevent street-level tracking of urban fire spread. 

`FireSpreadML` addresses this need by providing a fully causal, autoregressive simulation platform designed primarily for **real-time inference and forecasting**. By utilizing universally accessible, public data feeds (such as the NASA FIRMS API for active fire detections and NOAA numerical weather models for live wind vectors), the tool empowers anyone—from the general public to emergency managers—to predict active fire spread. Instead of relying solely on real-time satellite views (which may be occluded or algorithmically masked), the software bridges the gap in satellite blindness by continuously feeding its own predictions forward. This enables real-time early warning and active tracking capabilities, in addition to high-fidelity physical reconstructions of past disasters.

# State of the field

Existing operational fire spread models, such as FARSITE and Prometheus, rely heavily on empirical equations (e.g., the Rothermel fire spread equation) calibrated for specific, localized fuel models. While highly effective for traditional wildland firefighting, these models can struggle with extreme urban-wildland interface (WUI) conflagrations where buildings act as structural fuel under hurricane-force winds. 

Recently, machine learning approaches have begun augmenting physical models by learning complex spatial patterns from historical satellite data. However, many deep learning fire models operate purely as nowcasting tools and suffer from feature leakage when future satellite frames are occluded. `FireSpreadML` provides a distinct scholarly contribution by enforcing strict causal autoregression. The model feeds its own cumulative predicted state forward, ensuring physical consistency and successfully breaching the urban WUI interface where traditional models and raw satellite feeds fail.

# Software design

`FireSpreadML` is built upon PyTorch and utilizes a modular architecture designed for rapid experimentation and geospatial alignment. The core features include:
- **Spatial Alignment:** Enforces top-down origin mapping (`origin="upper"`) across all raster layers to prevent y-axis inversions commonly found in geospatial arrays.
- **Autoregressive State Propagation:** To prevent feature leakage, active fire channels (`fire_mask_t0`, `goes_fire_mask`, `goes_fire_power`) are driven dynamically by the model's own past predictions rather than future ground-truth data.
- **Extreme Wind-Driven Seeding:** Allows the model to classify built-up land as burnable structural fuel when subjected to extreme wind vectors, realistically simulating ember spotting and urban conflagration.

# Research impact statement

`FireSpreadML` has been validated against the historic 2023 Lahaina Town catastrophe. The model successfully predicted the 1,239-hectare conflagration footprint, engulfing the town from the bypass to the coast, matching the post-fire ground truth boundaries established by the Fire Safety Research Institute (FSRI) report [@FSRI2023]. By overcoming the geostationary smoke occlusion limitations confirmed by UW-CIMSS satellite data [@UW_CIMSS2023] and high-resolution Landsat 8 imagery [@NASA_Landsat2023], this software provides researchers with a vital tool for forensic fire reconstruction, climate impact assessment, and the development of future early warning systems.

# AI usage disclosure

Generative AI (including Anthropic Claude, Google Gemini, and the Antigravity agentic framework) was used to assist in the code generation, architecture design, repository documentation, and formatting of this manuscript. All AI-generated outputs and code were rigorously verified, validated against real-world metrics, and overseen by the human author.

# Acknowledgements

We acknowledge the use of imagery and data from the UW-CIMSS Satellite Blog, the NASA Earth Observatory, and NOAA for validation and testing.

# References
