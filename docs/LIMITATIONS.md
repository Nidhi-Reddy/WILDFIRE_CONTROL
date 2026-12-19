# Limitations (read before quoting any number)

1. Fuel properties are **estimated** from land-cover classes; WorldCover has no fuel load, depth, particle size or
   species (eucalyptus, wattle, shola grassland are all "tree cover" or "grassland").
2. The simulator is Rothermel-*structured* but not a full Rothermel implementation and is **not calibrated** against
   observed 100 m fire progression (none available for the AOI). No spotting, crown fire, live fuel moisture or
   terrain-induced wind.
3. Scenario weather is synthetic within fire-season ranges; ERA5-Land would add observed weather but is ~9 km, so it
   is spatially uniform over this 6.4 km grid anyway.
4. Strategy comparisons are simulated outcomes. Suppression capability limits and production rates are inputs from
   common fire-suppression guidance, not measured effectiveness. No road network (engines use open, gentle terrain).
5. The spread model is valid at 1 km/daily in the USA. It is not applied to the 100 m Nilgiris grid. Its threshold was
   chosen to maximise F1 on the eval split and it over-predicts area (ratio 2.2).
6. The fire-activity model is not trained in this build (needs a FIRMS MAP_KEY); risk maps therefore use simulated burn
   probability with uniform ignitions.
7. Population exposure is not computed (no population layer); infrastructure exposure uses WorldCover built-up cells.
8. 30 scenarios on one AOI; results may differ elsewhere. Tuning picked asset_weight = 0 (minimises burned area);
   higher weights traded ~13 ha more burned area for fewer exposed built-up cells on tuning seeds.
