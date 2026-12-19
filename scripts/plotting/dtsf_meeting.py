"""Generate matched 1995–96 DTSF figures from shuga classification and history stores."""
import argparse
import shutil
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from shuga.configs import RunSpec,ClassificationSpec,MetricsSpec,ShugaPaths
from shuga.io import load_cice,load_classified,load_metrics
from shuga.metrics.calculations import compute_area_series,compute_volume_series,compute_thickness_series,compute_persistence_mask
from shuga.plotting.cice import CICEPlotter
from shuga.core.regions import ANTARCTIC_8_REGIONS

CASES=("dtsf-ctrl","dtsf-waves-only","dtsf-baseline")
GROUP="LFI-waves-dyntens"
METHOD="binary-days"
# Fixed physical scales shared by every experiment, date and region.
# All CPT series are [minimum, maximum], never an increment.
SCALES={
    "aice":("cmocean/ice",[0,1],"Sea-ice concentration (fraction)"),
    "hi":("cmocean/thermal",[0,3],"Effective thickness (m)"),
    "FIHI_TS":("cmocean/thermal",[0,3],"Fast-ice effective thickness (m)"),
    "FIC":("cmocean/ice",[0,1],"Fast-ice concentration (fraction)"),
    "strength":("cmocean/matter",[0,50000],"Compressive strength (native units)"),
    "divu":("cmocean/balance",[-20,20],"Divergence (native units)"),
    "shear":("cmocean/speed",[0,40],"Shear (native units)"),
    "FIHI_ice":("cmocean/thermal",[0,3],"Ice-covered fast-ice thickness (m)"),
    "fsdrad":("cmocean/deep",[0,1000],"Floe radius (native units)"),
    "wave_sig_ht":("cmocean/amp",[0,6],"Significant wave height (m)"),
    "ktens_eff":("cmocean/matter",[0.01,0.20],"Effective tensile coefficient (1)"),
    "dtens_flarge":("cmocean/dense",[0,1],"Large-floe ice-area fraction (1)"),
    "FIP":("cmocean/ice",[0,100],"Fast-ice persistence (%)"),
}
# 29–31 December 1996 have invalid centred classification in this pilot.
# Retain raw histories and raw CSVs; do not display these FI values as true zero.
FI_VALID_END=pd.Timestamp("1996-12-28")
YEAR_START="1996-01-01"
YEAR_END="1996-12-31"
FI_FIELDS={"FIC","FIHI_TS","FIHI_ice"}

def raw_fields(case):
    fields=["aice","hi","strength","divu","shear"]
    if case!=CASES[0]: fields+=["fsdrad","wave_sig_ht"]
    if case==CASES[2]: fields+=["ktens_eff","dtens_flarge"]
    return fields

def daily_fields(case):
    return raw_fields(case)+["FIC","FIHI_TS","FIHI_ice"]

def selected_fields(case, requested):
    return [name for name in daily_fields(case) if not requested or name in requested]

def plot_curve(s, domain):
    return s.where(s.index<=FI_VALID_END) if domain=="FI" else s

def frame_path(out,case,field,region,tag):
    return out/case/field/region/f"{tag}_{case}_{field}_{METHOD}.png"

def animate_frames(out,case,fields,regions,fps):
    ffmpeg=shutil.which("ffmpeg")
    if not ffmpeg: raise RuntimeError("ffmpeg not found; load the NCI ffmpeg module")
    dates=pd.date_range(YEAR_START,YEAR_END)
    for field in fields:
        for region in regions:
            paths=[frame_path(out,case,field,region,t.strftime("%Y%m%d")) for t in dates]
            missing=[p for p in paths if not p.is_file() or p.stat().st_size==0]
            if missing: raise RuntimeError(f"{case}/{field}/{region}: {len(missing)} missing frames; first: {missing[0]}")
            dest=out/"animations"/case/field/region/f"1996_{case}_{field}_{region}.mp4"
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.is_file() and dest.stat().st_size>0: continue
            tmp=dest.with_name(dest.stem+".tmp.mp4")
            with TemporaryDirectory(prefix="dtsf-frames-") as work:
                for i,path in enumerate(paths):
                    (Path(work)/f"{i:04d}.png").symlink_to(path.resolve())
                subprocess.run([ffmpeg,"-hide_banner","-loglevel","error","-y","-framerate",str(fps),
                    "-i",str(Path(work)/"%04d.png"),"-vf",
                    "scale=1600:1000:force_original_aspect_ratio=decrease,pad=1600:1000:(ow-iw)/2:(oh-ih)/2:white,setsar=1",
                    "-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)],check=True)
            tmp.replace(dest)
            print(f"Animation: {dest}",flush=True)


def context(case,domain="FI"):
    run=RunSpec(sim_name=case,start_date="1995-01-01",end_date="1996-12-31",
                hemisphere="SH",project="gv90",user="da1339",experiment_group=GROUP)
    method="raw" if domain=="SI" else METHOD
    cls=ClassificationSpec(ice_type=domain,grid_type="Tc",methods=(method,))
    met=MetricsSpec(methods=(method,))
    paths=ShugaPaths(run_cfg=run,cls_cfg=cls,met_cfg=met)
    p=CICEPlotter(run_cfg=run,cls_cfg=cls,met_cfg=met,pth_cfg=paths,chunks={"time":7})
    return dict(run_cfg=run,cls_cfg=cls,met_cfg=met,pth_cfg=paths),p

def write_table(path,rows):
    # Values are directly computed from the selected time series; no findings inferred.
    lines=[r"\begin{tabular}{lrrrrr}",r"\toprule",
           r"Metric & Ctrl & Waves & DTSF & $\Delta_W$ & $\Delta_T$\\",r"\midrule"]
    for label,values in rows:
        c,w,t=values
        lines.append(label+" & "+" & ".join(f"{x:.3g}" for x in (c,w,t,w-c,t-w))+r"\\")
    lines.extend([r"\bottomrule",r"\end{tabular}"])
    path.write_text("\n".join(lines)+"\n")

def _tarea_scale(units, raw_total):
    """Resolve area units for this complete Southern Hemisphere grid.

    A missing unit must not silently introduce a factor of 10^4 or 10^6.
    The hemisphere is about 2.55e14 m2, or about 2e14 m2 if land is excluded.
    This conservative range is specific to the full SH DTSF analysis.
    """
    units=str(units or "").lower().strip().replace(" ","").replace("**","").replace("^","").replace("²","2")
    factors={"m2":1.0,"cm2":1e-4,"km2":1e6}
    if units and units not in factors:
        raise ValueError(f"Unexpected tarea units: {units!r}")
    candidates=[units] if units else list(factors)
    valid=[u for u in candidates if 8e13 <= raw_total*factors[u] <= 2.8e14]
    if len(valid)!=1:
        raise ValueError(f"Cannot verify SH tarea scale: units={units!r}, raw area sum={raw_total:.6g}, candidates={valid}")
    u=valid[0]
    return u,factors[u]

def _tarea_m2(area):
    area=area.isel(time=0,drop=True) if "time" in area.dims else area
    if area.ndim!=2:
        raise ValueError(f"Expected 2-D tarea, got {area.dims}")
    area=area.load()
    values=np.asarray(area.values,dtype="float64")
    if np.any(np.isfinite(values)&(values<0)):
        raise ValueError("Negative finite values in tarea")
    raw_total=float(np.sum(values[np.isfinite(values)],dtype="float64"))
    declared=area.attrs.get("units","")
    units,scale=_tarea_scale(declared,raw_total)
    print(f"tarea: declared units={declared!r}; resolved={units}; SH area={raw_total*scale:.6g} m2",flush=True)
    result=area.astype("float64")*scale
    result.attrs=dict(area.attrs,units="m2")
    return result

def native_series(out, *, preview=False, cached=None):
    ts_out=out/"timeseries"
    ts_out.mkdir(parents=True,exist_ok=True)
    """Use existing shuga metric formulae with ice-covered, not effective, thickness.

    CICE history hi is volume per grid-cell area. hi/aice is the ratio of
    daily means, not a mean of instantaneous floe thickness.
    """
    cases=CASES[:2] if preview else CASES
    if cached is not None:
        df=pd.read_csv(cached,parse_dates=["date"])
        if set(df.case)!=set(cases):
            raise ValueError("Cached native metrics do not contain the requested experiments")
    else:
        rows=[]
        for case in cases:
            for domain in ("FI","SI"):
                cfg,_=context(case,domain)
                method=METHOD if domain=="FI" else "raw"
                ds=load_cice(**cfg,variables=["aice","hi","tarea"],hemisphere="SH",chunks={"time":7})
                if domain=="FI":
                    mask=load_classified(**cfg,classification=method,variables=["FI_mask"],hemisphere="SH",chunks={"time":7})["FI_mask"]
                    ds,mask=xr.align(ds,mask,join="inner")
                else:
                    # Total sea ice is derived from concentration, not a stored SI classification.
                    mask=ds.aice>=cfg["cls_cfg"].aice_thresh
                if not ds.sizes.get("time",0): raise ValueError("No common history/classification dates")
                area=_tarea_m2(ds.tarea)
                covered=ds.aice>0
                mask=mask.fillna(False).astype(bool)&covered
                h=ds.hi.where(covered)/ds.aice.where(covered)
                area_ts=compute_area_series(ds.aice,area,mask,name="area",long_name="Concentration-weighted ice area",scale=cfg["met_cfg"].area_scale)
                thick=compute_thickness_series(ds.aice,h,area,mask,name="thickness",long_name="Ice-covered mean thickness")
                series={"area_1000km2":area_ts,"thickness_m":thick}
                if not preview:
                    series["volume_km3"]=compute_volume_series(ds.aice,h,area,mask,name="volume",long_name="Native CICE ice volume")/1e9
                    series["extent_km2"]=compute_area_series(xr.ones_like(ds.aice),area,mask,name="extent",long_name="Classified ice extent")/1e6
                computed=xr.Dataset(series).compute()
                for i,t in enumerate(computed.time.values):
                    rows.append(dict(case=case,domain=domain,date=pd.Timestamp(t),**{name:float(computed[name].values[i]) for name in series}))
                ds.close()
                print(f"Computed native {domain} metrics for {case}",flush=True)
        df=pd.DataFrame(rows)
    df.to_csv(out/"native_thickness_volume.csv",index=False)
    if preview:
        # This is an explicitly two-case preview, in a separate output directory.
        # Never generate a three-case contrast/table without the DTSF baseline.
        for domain in ("FI","SI"):
            for field,units,filename,label in (
                ("area_1000km2","10³ km²",f"{domain}A_total.png","area"),
                ("thickness_m","m",f"{domain}T_native_total.png","ice-covered mean thickness"),
            ):
                _,plotter=context(cases[0],domain)
                curves={case:plot_curve(df[(df.case==case)&(df.domain==domain)].set_index("date")[field],domain) for case in cases}
                plotter.plot_tabular_timeseries(curves,output_path=ts_out/filename,
                    title=f"{domain} {label}: control and waves only (DTSF pending)",ylabel=units)
        return
    stats=df[(df.date.dt.year==1996)&(df.date<=FI_VALID_END)].groupby(["domain","case"])[["volume_km3","thickness_m","extent_km2"]].mean()
    stats.to_csv(out/"1996_native_summary.csv")
    rows_table=[]
    for domain in ("FI","SI"):
        for name,label in (("volume_km3",r"Volume (km$^3$)"),("thickness_m",r"Thickness (m)"),("extent_km2",r"Extent (km$^2$)")):
            rows_table.append((domain+" "+label,[stats.loc[(domain,case),name] for case in CASES]))
    write_table(out/"1996_native_table.tex",rows_table)
    for domain in ("FI","SI"):
        for field,units,tag in (("volume_km3","km³","V"),("thickness_m","m","T"),("extent_km2","km²","E")):
            _,plotter=context(CASES[0],domain)
            curves={case:plot_curve(df[(df.case==case)&(df.domain==domain)].set_index("date")[field],domain) for case in CASES}
            plotter.plot_tabular_timeseries(curves,output_path=ts_out/f"{domain}{tag}_native_total.png",
                title=domain+" native CICE "+field.split("_")[0],ylabel=units)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--mode",choices=("series","maps","fip","animations","native","preview","metrics-preview","native-cached"),required=True)
    ap.add_argument("--case",choices=CASES)
    ap.add_argument("--plot-backend",choices=("gmt",),default="gmt")
    ap.add_argument("--native-csv",type=Path)
    ap.add_argument("--regions",default=",".join(ANTARCTIC_8_REGIONS))
    ap.add_argument("--stride",type=int,default=1)
    ap.add_argument("--fields",default="",help="Optional comma-separated map fields; default all applicable")
    ap.add_argument("--fps",type=int,default=12)
    ap.add_argument("--start",default=YEAR_START)
    ap.add_argument("--end",default=YEAR_END)
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    regions=a.regions.split(",")
    ts_out=a.out/"timeseries"
    if a.mode in ("series","metrics-preview"): ts_out.mkdir(parents=True,exist_ok=True)
    if a.fps<1: ap.error("--fps must be positive")
    if a.stride<1: ap.error("--stride must be positive")
    if any(r not in ANTARCTIC_8_REGIONS for r in regions): ap.error("Unknown region")
    requested=set(a.fields.split(",")) if a.fields else set()
    if requested-set(SCALES): ap.error("Unknown field")
    if a.mode in ("native","preview","native-cached"):
        if a.mode=="native-cached" and a.native_csv is None: ap.error("--native-csv required")
        native_series(a.out,preview=a.mode=="preview",cached=a.native_csv)
        return
    if a.mode=="metrics-preview":
        for domain,names in (("FI",("FIA","FIT")),("SI",("SIA","SIT"))):
            method=METHOD if domain=="FI" else "raw"
            with_data=[]
            for case in CASES[:2]:
                cfg,_=context(case,domain)
                with load_metrics(**cfg,classification=method,chunks=None) as ds:
                    with_data.append(ds[list(names)].load())
            for name in names:
                _,plotter=context(CASES[0],domain)
                curves={case:plot_curve(pd.Series(ds[name].values,index=pd.to_datetime(ds.time.values)),domain) for case,ds in zip(CASES[:2],with_data)}
                plotter.plot_tabular_timeseries(curves,output_path=ts_out/f"{name}_total.png",
                    title=f"{name}: stored shuga metric (DTSF pending)",ylabel=str(with_data[0][name].attrs.get("units","")))
        return
    if a.mode=="series":
        rows=[]
        for domain,names in (("FI",("FIA","FIT","FIV")),("SI",("SIA","SIT","SIV"))):
            method=METHOD if domain=="FI" else "raw"
            for case in CASES:
                cfg,_=context(case,domain)
                ds=load_metrics(**cfg,classification=method,chunks={"time":31})
                for name in names:
                    for region in (["total"]+regions if name in ("FIA","FIT","SIA","SIT") else ["total"]):
                        da=ds[name] if region=="total" else ds[name+"_by_region"].sel(region=region)
                        units=str(da.attrs.get("units",""))
                        for t,v in zip(da.time.values,da.values):
                            rows.append(dict(case=case,metric=name,region=region,date=pd.Timestamp(t),value=float(v),units=units))
        frame=pd.DataFrame(rows)
        frame.to_csv(a.out/"shuga_metrics_daily.csv",index=False)
        wide=frame.pivot(index=["metric","region","date","units"],columns="case",values="value").reset_index()
        wide["waves_effect"]=wide[CASES[1]]-wide[CASES[0]]
        wide["DTSF_effect"]=wide[CASES[2]]-wide[CASES[1]]
        wide["combined_effect"]=wide[CASES[2]]-wide[CASES[0]]
        wide.to_csv(a.out/"shuga_metrics_contrasts.csv",index=False)
        stats=wide[(wide.date.dt.year==1996)&(wide.date<=FI_VALID_END)].groupby(["metric","region","units"])[list(CASES)+["waves_effect","DTSF_effect","combined_effect"]].mean()
        stats.to_csv(a.out/"1996_shuga_summary.csv")
        print(stats.to_string(),flush=True)
        table=[]
        for (metric,region,units),row in stats.iterrows():
            if region=="total" and metric in ("FIA","SIA"):
                label=metric+" "+r"(\texttt{\detokenize{"+units+"}})"
                table.append((label,[row[case] for case in CASES]))
        write_table(a.out/"1996_area_table.tex",table)
        for (name,region),sub in wide.groupby(["metric","region"]):
            domain=name[:2]
            _,p=context(CASES[0],domain)
            method=METHOD if domain=="FI" else "raw"
            curves={case:plot_curve(sub.set_index("date")[case],domain) for case in CASES}
            p.plot_tabular_timeseries(curves,output_path=ts_out/f"{name}_{region}.png",
                title=f"{name} {region}",ylabel=str(sub.units.iloc[0]))
            if name in ("FIA","SIA") and region=="total":
                curves={"Waves - control":plot_curve(sub.set_index("date").waves_effect,domain),
                        "Baseline - control":plot_curve(sub.set_index("date").combined_effect,domain)}
                p.plot_tabular_timeseries(curves,output_path=ts_out/f"{name}_delta_total.png",
                    title=f"{name}: matched differences",ylabel=str(sub.units.iloc[0]),zero_line=True)
        return
    if not a.case: ap.error("--case required for maps/fip/animations")
    fields=selected_fields(a.case,requested)
    if a.mode=="animations":
        if not fields: ap.error("No applicable animation fields")
        animate_frames(a.out,a.case,fields,regions,a.fps)
        return
    if a.mode=="maps" and not fields: ap.error("No applicable daily fields (FIP uses --mode fip)")
    cfg,p=context(a.case)
    # Only open what is needed; monthly map jobs still read the existing stores.
    names=["aice"] if a.mode=="fip" else list(dict.fromkeys(
        ["aice"]+(["hi"] if set(fields)&{"hi","FIHI_TS","FIHI_ice"} else [])+
        [f for f in fields if f in raw_fields(a.case)]))
    ds=load_cice(**cfg,variables=names+["TLON","TLAT"],hemisphere="SH",chunks={"time":7})
    lon,lat=ds["TLON"].load(),ds["TLAT"].load()
    need_mask=a.mode=="fip" or bool(set(fields)&FI_FIELDS)
    if need_mask:
        masks=load_classified(**cfg,classification=METHOD,variables=["FI_mask"],hemisphere="SH",grid_type="Tc",chunks={"time":7})
        mask=masks["FI_mask"]
    def draw(x,field,region,tag,subtitle=None):
        reg=ANTARCTIC_8_REGIONS[region]["plot_region"]
        out=frame_path(a.out,a.case,field,region,tag)
        out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists() and out.stat().st_size>0: return
        cmap,series,label=SCALES[field]
        # Native metadata are authoritative for quantities with uncertain units.
        if field in {"strength","divu","shear","fsdrad"}:
            label=label.replace("native units",str(x.attrs.get("units") or "native units"))
        title=f"{a.case} {region} {field} {tag}" if subtitle is None else f"{a.case} {region} {field} {subtitle}"
        tmp=out.with_name(out.stem+".tmp.png")
        p.plot_regional_field(x,lon,lat,region=reg,output_path=tmp,
                              title=title,cmap=cmap,series=series,
                              colorbar_label=label,fig_size=12,
                              colorbar_position="JBC+w8c/0.35c+h+jTC+o0c/0.4c")
        tmp.replace(out)
        print(out,flush=True)
    if a.mode=="fip":
        # Annual FIP uses only valid classified days, not the false zeros at the end.
        valid=pd.date_range(YEAR_START,FI_VALID_END)
        if not valid.isin(pd.DatetimeIndex(mask.time.values)).all():
            raise ValueError("Missing valid dates in annual FI classification")
        fip=compute_persistence_mask(mask.sel(time=valid),name="FIP",long_name="Fast ice persistence").compute()
        for region in regions:
            draw(fip.where(fip>0),"FIP",region,"period",f"1996 ({len(valid)} valid days)")
        return
    dates=pd.date_range(a.start,a.end)[::a.stride]
    if not len(dates) or not dates.isin(pd.DatetimeIndex(ds.time.values)).all():
        raise ValueError("Selected daily history dates missing")
    if need_mask:
        valid=dates[dates<=FI_VALID_END]
        if not valid.isin(pd.DatetimeIndex(mask.time.values)).all():
            raise ValueError("Selected valid classification dates missing")
    for t in dates:
        tag=t.strftime("%Y%m%d")
        if all(frame_path(a.out,a.case,f,r,tag).is_file() and
               frame_path(a.out,a.case,f,r,tag).stat().st_size>0 for f in fields for r in regions):
            continue
        day=ds.sel(time=t).load()
        ice=day.aice>.15
        if need_mask:
            m=mask.sel(time=t).load().fillna(False).astype(bool) if t<=FI_VALID_END else xr.zeros_like(day.aice,dtype=bool)
        values={name:day[name].where(ice) for name in names if name!="aice"}
        values["aice"]=day.aice.where(day.aice>0)
        if "FIC" in fields: values["FIC"]=day.aice.where(m)
        if "FIHI_TS" in fields: values["FIHI_TS"]=day.hi.where(m)
        if "FIHI_ice" in fields: values["FIHI_ice"]=(day.hi/day.aice.where(day.aice>0)).where(m)
        # Audit bounded diagnostics without changing the data or palette limits.
        for field in ("dtens_flarge","ktens_eff"):
            if field in fields:
                arr=np.asarray(values[field].values)
                finite=arr[np.isfinite(arr)]
                if finite.size:
                    lo,hi=SCALES[field][1]
                    outside=np.count_nonzero((finite<lo-1e-6)|(finite>hi+1e-6))
                    quantiles=np.quantile(finite,[.01,.5,.99])
                    print(f"{tag} {field}: min={finite.min():.6g}, max={finite.max():.6g}, "
                          f"p01/p50/p99={quantiles.tolist()}, outside expected bounds={outside}/{finite.size}; units={day[field].attrs.get('units')!r}",flush=True)
        if {"dtens_flarge","ktens_eff"}<=set(fields):
            residual=values["ktens_eff"]-(0.01+0.19*values["dtens_flarge"])
            finite=np.abs(residual.values[np.isfinite(residual.values)])
            if finite.size:
                print(f"{tag} |Keff-(0.01+0.19*FL)| p50/p99/max="
                      f"{np.quantile(finite,[.5,.99,1]).tolist()}; compare daily averaging/neutral conditioning",flush=True)
        for field in fields:
            for region in regions:
                subtitle=f"{tag} (classification unavailable)" if field in FI_FIELDS and t>FI_VALID_END else None
                draw(values[field],field,region,tag,subtitle)

if __name__=="__main__": main()
