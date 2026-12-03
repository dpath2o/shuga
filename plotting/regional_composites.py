"""Build eight-region manuscript panels from existing Shuga PNG exports.

This is a layout-only montage helper: it does not recompute grid cells,
interpolate fields, change map projections or claim common temporal coverage.
Prefer native PyGMT multi-panel exports for manuscript-grade publication.
"""
from pathlib import Path
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

REGION_ORDER = ("DML", "WIO", "EIO", "Aus", "VOL", "AS", "BS", "WS")
REGION_NAME = {"DML":"DML","WIO":"WIO","EIO":"EIO","Aus":"Aus",
               "VOL":"VOL","AS":"AS","BS":"BS","WS":"Weddell"}
FORM_BOTTOM = {"DML":.76,"WIO":.735,"EIO":.74,"Aus":.68,
               "VOL":.79,"AS":.70,"BS":.75,"WS":.79}
FIP_PALETTE = ("#2c9b60","#9fba70","#e8b47d","#a2a1a0","#2985bf")
FORM_PALETTE = ("#fff1b8","#fdab7a","#e85d62","#a32161","#2d1237")

def plot_regional_png_montage(files, output, *, family="fip", dpi=180,
                             note=None):
    """Montage 8 region PNGs without altering original map pixels.

    files: mapping of each REGION_ORDER key to original PNG path.
    family: 'fip' (-1..1) or 'form_factor' (0..3).
    Each source is cropped to hide independent title/colorbar/statistics
    using artwork-specific fractional extents. Crop bounds need rechecking
    if the PNG producer changes. The new shared colorbar is a presentation
    legend based on approximate existing colours, NOT new data rendering.
    """
    if family not in ("fip","form_factor"):
        raise ValueError("family must be 'fip' or 'form_factor'")
    missing = [r for r in REGION_ORDER if r not in files or not Path(files[r]).is_file()]
    if missing: raise FileNotFoundError(f"Missing regional PNGs: {missing}")
    output = Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig, axes = plt.subplots(2,4,figsize=(19,9),facecolor="white")
    fig.subplots_adjust(left=.025,right=.985,top=.95,bottom=.16,
                        wspace=.03,hspace=.10)
    for i, (r,ax) in enumerate(zip(REGION_ORDER,axes.flat)):
        with Image.open(files[r]) as original:
            img=original.convert("RGB")
        w,h=img.size
        top=round(h*(.075 if family=="fip" else .065))
        bot=round(h*((.76 if r=="Aus" else .85) if family=="fip"
                     else FORM_BOTTOM[r]))
        ax.imshow(img.crop((0,top,w,bot)))
        ax.set_axis_off()
        ax.text(.025,.96,f"{chr(97+i)}) {REGION_NAME[r]}",
                transform=ax.transAxes,ha="left",va="top",
                fontsize=12,fontweight="bold",color="black",
                bbox={"facecolor":"white","alpha":.88,"edgecolor":"none","pad":3})
    lo,hi=(-1,1) if family=="fip" else (0,3)
    palette=FIP_PALETTE if family=="fip" else FORM_PALETTE
    cmap=LinearSegmentedColormap.from_list(family,palette)
    cax=fig.add_axes([.27,.105,.46,.014])
    cb=fig.colorbar(ScalarMappable(norm=Normalize(lo,hi),cmap=cmap),
                    cax=cax,orientation="horizontal")
    cb.set_label("FIP difference (Cs-high minus AF2020)" if family=="fip"
                 else r"Combined form factor magnitude $|F_{2xy}|$",
                 fontsize=12,labelpad=5)
    cb.ax.tick_params(labelsize=10)
    if note:
        fig.text(.5,.025,note,ha="center",fontsize=9)
    fig.savefig(output,dpi=dpi,facecolor="white")
    plt.close(fig)
    return output
