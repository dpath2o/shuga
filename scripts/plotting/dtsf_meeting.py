"""Generate matched 1995–96 DTSF figures from shuga classification and history stores."""
import argparse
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
SCALES={"aice":("viridis",[0,1,.05]),"hi":("viridis",[0,3,.1]),
        "FIHI_TS":("viridis",[0,3,.1]),"FIC":("viridis",[0,1,.05]),
        "strength":("viridis",[0,50000,2500]),"divu":("polar",[-20,20,2]),"shear":("viridis",[0,40,2]),"FIHI_ice":("viridis",[0,3,.1]),"fsdrad":("viridis",[0,1000,50]),
        "wave_sig_ht":("viridis",[0,6,.25]),"ktens_eff":("viridis",[.01,.2,.01]),
        "dtens_flarge":("viridis",[0,1,.05]),"FIP":("viridis",[0,100,5])}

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
                curves={case:df[(df.case==case)&(df.domain==domain)].set_index("date")[field] for case in cases}
                plotter.plot_tabular_timeseries(curves,output_path=out/filename,
                    title=f"{domain} {label}: control and waves only (DTSF pending)",ylabel=units)
        return
    stats=df[df.date.dt.year==1996].groupby(["domain","case"])[["volume_km3","thickness_m","extent_km2"]].mean()
    stats.to_csv(out/"1996_native_summary.csv")
    rows_table=[]
    for domain in ("FI","SI"):
        for name,label in (("volume_km3",r"Volume (km$^3$)"),("thickness_m",r"Thickness (m)"),("extent_km2",r"Extent (km$^2$)")):
            rows_table.append((domain+" "+label,[stats.loc[(domain,case),name] for case in CASES]))
    write_table(out/"1996_native_table.tex",rows_table)
    for domain in ("FI","SI"):
        for field,units,tag in (("volume_km3","km³","V"),("thickness_m","m","T"),("extent_km2","km²","E")):
            _,plotter=context(CASES[0],domain)
            curves={case:df[(df.case==case)&(df.domain==domain)].set_index("date")[field] for case in CASES}
            plotter.plot_tabular_timeseries(curves,output_path=out/f"{domain}{tag}_native_total.png",
                title=domain+" native CICE "+field.split("_")[0],ylabel=units)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--mode",choices=("series","maps","native","preview","metrics-preview","native-cached"),required=True)
    ap.add_argument("--case",choices=CASES)
    ap.add_argument("--plot-backend",choices=("gmt",),default="gmt")
    ap.add_argument("--native-csv",type=Path)
    ap.add_argument("--regions",default=",".join(ANTARCTIC_8_REGIONS))
    ap.add_argument("--stride",type=int,default=15)
    ap.add_argument("--fields",default="",help="Optional comma-separated map fields; default all applicable")
    ap.add_argument("--priority-date",default="1996-06-15")
    ap.add_argument("--start",default="1996-04-01")
    ap.add_argument("--end",default="1996-11-30")
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    regions=a.regions.split(",")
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
                curves={case:pd.Series(ds[name].values,index=pd.to_datetime(ds.time.values)) for case,ds in zip(CASES[:2],with_data)}
                plotter.plot_tabular_timeseries(curves,output_path=a.out/f"{name}_total.png",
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
        stats=wide[wide.date.dt.year==1996].groupby(["metric","region","units"])[list(CASES)+["waves_effect","DTSF_effect","combined_effect"]].mean()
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
            curves={case:sub.set_index("date")[case] for case in CASES}
            p.plot_tabular_timeseries(curves,output_path=a.out/f"{name}_{region}.png",
                title=f"{name} {region}",ylabel=str(sub.units.iloc[0]))
            if name in ("FIA","SIA") and region=="total":
                curves={"Waves - control":sub.set_index("date").waves_effect,
                        "DTSF - waves":sub.set_index("date").DTSF_effect}
                p.plot_tabular_timeseries(curves,output_path=a.out/f"{name}_delta_total.png",
                    title=f"{name}: matched differences",ylabel=str(sub.units.iloc[0]),zero_line=True)
        return
    if not a.case: ap.error("--case required for maps")
    cfg,p=context(a.case)
    names=["aice","hi","strength","divu","shear"]
    if a.case!=CASES[0]: names+=["fsdrad","wave_sig_ht"]
    if a.case==CASES[2]: names+=["ktens_eff","dtens_flarge"]
    ds=load_cice(**cfg,variables=names+["TLON","TLAT"],hemisphere="SH",chunks={"time":7})
    masks=load_classified(**cfg,classification=METHOD,variables=["FI_mask"],hemisphere="SH",grid_type="Tc",chunks={"time":7})
    ds,mask=xr.align(ds,masks["FI_mask"],join="inner")
    if not ds.sizes.get("time",0): raise ValueError("No common history/classification dates")
    lon,lat=ds["TLON"].load(),ds["TLAT"].load()
    dates=pd.DatetimeIndex(ds.time.values)
    selected=dates[(dates>=pd.Timestamp(a.start))&(dates<=pd.Timestamp(a.end))][::a.stride]
    if not len(selected): raise ValueError("No selected map dates")
    # Produce the presentation date first, then the remaining chronology.
    priority=pd.Timestamp(a.priority_date)
    selected=([priority]+[t for t in selected if t!=priority]) if priority in selected else list(selected)
    def draw(x,field,region,tag):
        reg=ANTARCTIC_8_REGIONS[region]["plot_region"]
        if requested and field not in requested: return
        out=a.out/a.case/field/region/f"{tag}_{a.case}_{field}_{METHOD}.png"
        out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists() and out.stat().st_size>0: return
        print(f"Rendering PyGMT: {out}",flush=True)
        cmap,series=SCALES[field]
        tmp=out.with_name(out.stem+".tmp.png")
        p.plot_regional_field(x,lon,lat,region=reg,output_path=tmp,
                              title=f"{a.case} {region} {field} {tag}",
                              cmap=cmap,series=series,colorbar_label=field,fig_size=12)
        tmp.replace(out)
        print(out,flush=True)
    for t in selected:
        day=ds.sel(time=t).load()
        m=mask.sel(time=t).load().fillna(False).astype(bool)
        ice=day.aice>.15
        # Preserve native hi convention; do not silently convert to floe thickness.
        fields={"aice":day.aice.where(ice),"hi":day.hi.where(ice),
                "FIHI_TS":day.hi.where(m),"FIHI_ice":(day.hi/day.aice.where(day.aice>0)).where(m),"FIC":day.aice.where(m)}
        fields.update({n:day[n].where(ice) for n in names if n not in ("aice","hi")})
        for field,x in fields.items():
            for region in regions: draw(x,field,region,t.strftime("%Y%m%d"))
    # Persistence over the common requested period; edge handling inherited from shuga.
    if not requested or "FIP" in requested:
        fip=compute_persistence_mask(mask.sel(time=slice(a.start,a.end)),name="FIP",long_name="Fast ice persistence").compute()
        for region in regions: draw(fip.where(fip>0),"FIP",region,"period")

if __name__=="__main__": main()
