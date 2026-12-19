# Dataset and citation register

| Dataset | Used for | Status in this build | Licence | Citation |
|---|---|---|---|---|
| Copernicus DEM GLO-30 (tile N11 E076) | elevation → slope, aspect, hillshade; travel speed | bundled raw tile + processed grid | Copernicus DEM licence (attribution in README) | ESA / Copernicus, Copernicus DEM GLO-30 |
| ESA WorldCover 10 m 2021 v200 (tile N09E075, AOI clip) | land cover → estimated fuels, non-burnable mask, built-up exposure | bundled clip | CC BY 4.0 | Zanaga, D. et al. (2022). ESA WorldCover 10 m 2021 v200. Zenodo. doi:10.5281/zenodo.7254221 |
| Next Day Wildfire Spread (NDWS) | train/validate/test the spread model (1 km, daily, USA) | downloaded from the Hugging Face xarray mirror; not bundled (1.6 GB) | CC BY 4.0 | Huot, F. et al. (2022). Next Day Wildfire Spread. IEEE TGRS. arXiv:2112.02447 |
| NASA FIRMS VIIRS 375 m active fire | fire-activity (ignition-proxy) labels | optional; `fetch_firms.py` + `train_ignition_model.py` ready; needs MAP_KEY | open (EOSDIS data use policy) | NASA VIIRS Land Science Team. doi:10.5067/FIRMS/VIIRS/VNP14IMGT_NRT.002; Schroeder et al. (2014) RSE 143:85-96 |
| ERA5-Land hourly | observed weather for scenarios | adapter-ready (RasterAdapter reads NetCDF); not bundled | CC-BY | Muñoz Sabater, J. (2019). doi:10.24381/cds.e2161bac |
| OpenStreetMap | roads/buildings | not used (no access in build environment); WorldCover built-up used instead | ODbL | © OpenStreetMap contributors |
| WildfireSpreadTS, Canadian Fire Spread Dataset, Sentinel-2, MCD64A1, FSI portal | — | reviewed and not used (size, scope or access); see Phase 1 plan | — | — |

Distinctions kept: FIRMS = active-fire detections (hotspots at overpass time), **not** perimeters, burned area or
verified ignition points. NDWS = daily 1 km fire masks (progression). Burned-area products were not used.
