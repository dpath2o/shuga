"""Generate matched 1995–96 DTSF figures from shuga classification and history stores."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from shuga.configs import RunSpec,ClassificationSpec,MetricsSpec,ShugaPaths
from shuga.io import load_cice,load_classified
from shuga.plotting.cice import CICEPlotter
from shuga.core.regions import ANTARCTIC_8_REGIONS

CASES=("dtsf-ctrl","dtsf-waves-only","dtsf-baseline")
GROUP="LFI-waves-dyntens"
METHOD="binary-days"
SCALES={"aice":("viridis",[0,1,.05]),"hi":("viridis",[0,3,.1]),
        "FIHI_TS":("viridis",[0,3,.1]),"FIC":("viridis",[0,1,.05]),
        "strength":("viridis",[0,50000,2500]),"fsdrad":("viridis",[0,1000,50]),
        "wave_sig_ht":("viridis",[0,6,.25]),"ktens_eff":("viridis",[.01,.2,.01]),
        "dtens_flarge":("viridis",[0,1,.05]),"FIP":("viridis",[0,100,5])}

def context(case,domain="FI"):
    run=RunSpec(sim_name=case,start_date="1995-01-01",end_date="1996-12-31",
                hemisphere="SH",project="gv90",user="da1339",experiment_group=GROUP)
    cls=ClassificationSpec(ice_type=domain,grid_type="Tc",methods=(METHOD,))
    met=MetricsSpec(methods=(METHOD,))
    paths=ShugaPaths(run_cfg=run,cls_cfg=cls,met_cfg=met)
    p=CICEPlotter(run_cfg=run,cls_cfg=cls,met_cfg=met,pth_cfg=paths,chunks={"time":7})
    return dict(run_cfg=run,cls_cfg=cls,met_cfg=met,pth_cfg=paths),p

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--mode",choices=("series","maps"),required=True)
    ap.add_argument("--case",choices=CASES)
    ap.add_argument("--regions",default=",".join(ANTARCTIC_8_REGIONS))
    ap.add_argument("--stride",type=int,default=15)
    ap.add_argument("--start",default="1996-04-01")
    ap.add_argument("--end",default="1996-11-30")
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    regions=a.regions.split(",")
    if a.mode=="series":
        for domain,names in (("FI",("FIA","FIT","FIV")),("SI",("SIA","SIT","SIV"))):
            _,p=context(CASES[0],domain)
            for name in names:
                for region in (["total"]+regions if name in ("FIA","FIT","SIA","SIT") else ["total"]):
                    p.plot_timeseries_multi(name,METHOD,CASES,region=region,add_f2020=False,
                         output_path=str(a.out/f"{name}_{region}.png"))
        return
    if not a.case: ap.error("--case required for maps")
    cfg,p=context(a.case)
    names=["aice","hi","strength"]
    if a.case!=CASES[0]: names+=["fsdrad","wave_sig_ht"]
    if a.case==CASES[2]: names+=["ktens_eff","dtens_flarge"]
    ds=load_cice(**cfg,variables=names+["TLON","TLAT"],hemisphere="SH",chunks={"time":7})
    masks=load_classified(**cfg,classification=METHOD,variables=["FI_mask"],hemisphere="SH",grid_type="Tc",chunks={"time":7})
    ds,mask=xr.align(ds,masks["FI_mask"],join="inner")
    if not ds.sizes.get("time",0): raise ValueError("No common history/classification dates")
    pygmt=p._require_pygmt()
    lon,lat=ds["TLON"],ds["TLAT"]
    dates=pd.DatetimeIndex(ds.time.values)
    selected=dates[(dates>=pd.Timestamp(a.start))&(dates<=pd.Timestamp(a.end))][::a.stride]
    if not len(selected): raise ValueError("No selected map dates")
    def draw(x,field,region,tag):
        reg=ANTARCTIC_8_REGIONS[region]["plot_region"]
        data=p.pygmt_da_prep(x,lon=lon,lat=lat,region=reg)
        out=a.out/a.case/field/region/f"{tag}_{a.case}_{field}_{METHOD}.png"
        out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists(): return
        fig=pygmt.Figure()
        proj=p.projection_from_region(reg,fig_size=12)
        cmap,series=SCALES[field]
        pygmt.makecpt(cmap=cmap,series=series,continuous=True)
        p.pygmt_base_layer(fig,reg,proj,title=f"{a.case} {region} {field} {tag}")
        if not data.empty:
            fig.plot(x=data["lon"],y=data["lat"],style=p.plt_cfg.grid_style,fill=data["z"],cmap=True)
        fig.colorbar(position=p.plt_cfg.colorbar_position,frame=[f"x+l{field}"])
        fig.savefig(out)
        print(out,flush=True)
    for t in selected:
        day=ds.sel(time=t).load()
        m=mask.sel(time=t).load().fillna(False).astype(bool)
        ice=day.aice>.15
        # Preserve native hi convention; do not silently convert to floe thickness.
        fields={"aice":day.aice.where(ice),"hi":day.hi.where(ice),
                "FIHI_TS":day.hi.where(m),"FIC":day.aice.where(m,0)}
        fields.update({n:day[n].where(ice) for n in names if n not in ("aice","hi")})
        for field,x in fields.items():
            for region in regions: draw(x,field,region,t.strftime("%Y%m%d"))
    # Persistence over the common requested period; edge handling inherited from shuga.
    fip=100*mask.sel(time=slice(a.start,a.end)).mean("time",skipna=True).load()
    for region in regions: draw(fip,"FIP",region,"period")

if __name__=="__main__": main()
