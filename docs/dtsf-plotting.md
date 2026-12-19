# DTSF 1996 plotting-only atlas

From the SHUGA checkout on Gadi:

```bash
git pull --ff-only
bash scripts/plotting/submit_dtsf_plotting.sh --pilot-dry-run
bash scripts/plotting/submit_dtsf_plotting.sh --pilot
# Inspect the Australian sector 15 June maps, annual FIP, and time series.
bash scripts/plotting/submit_dtsf_plotting.sh --dry-run
bash scripts/plotting/submit_dtsf_plotting.sh --submit
```

The script uses the existing classification, history Zarr and metric stores, never
reruns conversion/classification/metrics, and records submitted PBS jobs. The
new root defaults to `$FIGS/pygmt-v2` (override with `PLOT_ROOT`). The pilot
populates that same root, so the full run can reuse its valid plots. Do not
run the full workflow until the pilot has finished successfully.

- Time series use `CICEPlotter.plot_tabular_timeseries` (PyGMT) and live under
  `timeseries/`. FIA and SIA delta **plots** show waves minus control and
  baseline minus control; the CSV still additionally retains baseline minus
  waves for incremental attribution. All regional FIA/SIA/FIT/SIT plots are
  included. Cached native volume/thickness/extent plots are rebuilt if a
  native CSV exists; otherwise the stored historical metrics are plotted.
- Daily maps follow the existing case/field/region layout, 1 January through
  31 December 1996 inclusive. Every palette is a cmocean master CPT with
  exactly two physical limits. The colourbar is anchored bottom-centre.
- FIP: one static `period_<case>_FIP_binary-days.png` per case/region.
  The last three dates are excluded from the persistence denominator (363
  valid days), since the supplied pilot classification ends with a suspect
  zero edge. Daily raw history maps still cover all 366 dates; FIC and
  FIHI frames on those final three dates explicitly show classification
  unavailable. Zero-persistence cells are not drawn.
- MP4s are stored under `animations/<case>/<field>/<region>/` and contain
  366 ordered frames at 12 fps. Encoding starts only after all twelve
  monthly map jobs succeed for the case, and checks that every frame exists.

The complete atlas comprises 87,840 daily PNGs, 240 MP4s and 24 static FIP
maps (8 regions; 8/10/12 applicable daily fields in control/waves/baseline).
Consider Gadi SU and storage availability before submitting. Override
`REGIONS` or `FIELDS` with comma-separated subsets, and `FPS` or `QUEUE`
as appropriate. The pilot defaults to Aus (override `PILOT_REGIONS`).
Use a fresh `PLOT_ROOT` if changing palette/range/style after a run, so
the restartable file-existence checks never reuse stale graphics.

## Dynamic tensile-strength diagnostics

`dtens_flarge` is the area-weighted fraction of ice belonging to large
floe bins (dimensionless, physical range 0–1), not a radius, growth rate
or signed anomaly. In the pilot the bin-centre diameter threshold is
300 m. `ktens_eff` is the effective dimensionless tensile coefficient,
not stress in Pa. With reference coefficient 0.2 and lower mapping scale
0.05, the nominal live mapping is `0.01 + 0.19*dtens_flarge`. These are
bounded absolute quantities: negative raw values are not physically
meaningful. Negative values would be meaningful for *differences*.
The plots keep fixed bounds across regions/cases/dates. The daily logs
report diagnostic min/max, percentiles, counts outside nominal bounds and
the mapping residual, to diagnose suspicious distributions or history
averaging/conditioning before altering display ranges.

The palette and centering choices are explicit in `dtsf_meeting.py`.
The scales for strength, floe radius and deformation retain the previous
numeric ranges; inspect history unit attributes and pilot output before
assuming a physical conversion. The 1996 simulation diagnostics are not
a direct measure of observed ice connectivity.

## Beamer

With the new root on your Mac, set `GraphicsRoot` to the new root and
keep `MapsRoot` equal to `GraphicsRoot`. In the Beamer source update
time-series image lookup from `\GraphicsRoot/#2` to
`\GraphicsRoot/timeseries/#2`, and likewise update the native-or-legacy
file-existence check. Update the two delta captions to baseline minus
control (not baseline minus waves). CSV summaries can still quote the
incremental rheological effect separately.

## Validation

Python compile, Bash syntax, dry-run dependency counts, and two-limit
palette checks can be run outside Gadi. Real GMT rendering and ffmpeg
codec/module availability must be confirmed by the pilot on Gadi.
