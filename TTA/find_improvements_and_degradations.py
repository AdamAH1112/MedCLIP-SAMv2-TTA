import pandas as pd
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot_differences(diff, names, title, out_file):

    mean_change = diff.mean()
    num_improved = (diff > 0).sum()
    num_degraded = (diff < 0).sum()


    positive_color = "tab:green"
    negative_color = "tab:red"
    colors = np.where(diff >= 0, positive_color, negative_color)

    fig, ax = plt.subplots(figsize=(max(8, len(diff) * 0.12), 4))

    ax.bar(np.arange(len(diff)), diff, color=colors, width=0.8)

    ax.axhline(0, color="black", linewidth=0.8) #baseline line

    #set img names as x axis ticks
    ax.set_xticks(np.arange(len(diff)))
    ax.set_xticklabels([Path(n).stem for n in names], rotation=90, fontsize=5)

    ax.set_xlim(-0.5, len(diff) - 0.5)
    ax.set_xlabel("image")

    ax.set_ylabel("difference vs baseline")    
    ax.set_title(f"{title}  (mean {mean_change:+.4f}, improved {num_improved}, worse {num_degraded})")

    fig.tight_layout()
    fig.savefig(out_file, dpi=300)
    plt.close(fig)


TTA_DIR = Path(__file__).parent
RUNS_DIR = TTA_DIR / "runs"

directories = [
    "breast/bin/",
    "breast/sal/",
    "brain/bin/",
    "brain/sal/"
]

directories = [Path(d) for d in directories]

baseline_dir_name = 'run_vanilla'
for d in directories:
    base_dir = RUNS_DIR / d

    baseline_file = [f for f in base_dir.rglob("metrics.csv") if baseline_dir_name in f.parts]
    if not baseline_file:
        print(f"skip {base_dir}: no baseline yet")
        continue
    baseline_file = baseline_file[0]


    comparisons = [f for f in base_dir.rglob("metrics.csv") if baseline_dir_name not in f.parts]
    comparisons = sorted(comparisons)

    df_baseline = pd.read_csv(baseline_file)


    dsc_list = []
    nsd_list = []

    for file in comparisons:
        df = pd.read_csv(file)

        # make sure rows are in same order
        df = df.set_index('Name').reindex(df_baseline['Name']).reset_index() 

        dsc_list.append(df['DSC'].to_numpy())
        nsd_list.append(df['NSD'].to_numpy())

    dsc_np = np.array(dsc_list)
    nsd_np = np.array(nsd_list)

    difference_dsc = dsc_np - df_baseline['DSC'].to_numpy()
    difference_nsd = nsd_np - df_baseline['NSD'].to_numpy()


    names    = df_baseline['Name'].to_numpy()
    base_dsc = df_baseline['DSC'].to_numpy()
    base_nsd = df_baseline['NSD'].to_numpy()

    NUM_TOP_STATS = 10
    out_path = base_dir / "improvements_degradations_dsc.txt"

    with open(out_path, "w") as out:
        print(f"baseline: {baseline_file.parent.parent.name}\n\n", file=out)

        for c, file in enumerate(comparisons):
            diff = difference_dsc[c] # change vs baseline for this run

            print(f"{file.parent.parent.name} {40*'*'}", file=out)
            mean_change = diff.mean()
            num_improved = (diff > 0).sum()
            num_degraded = (diff < 0).sum()
            num_identical = (diff == 0).sum()
            print(f"mean change {mean_change:+.4f} | improved {num_improved} | worse {num_degraded} | unchanged {num_identical}", file=out)

            print(f"top {NUM_TOP_STATS} improvements", file=out)
            largest_diffs = np.argsort(diff)[::-1][:NUM_TOP_STATS] # largest is most positive, hence best results
            for i in largest_diffs:      
                print(f"    {names[i]:12s} baseline: {base_dsc[i]:.4f}, run:{dsc_np[c, i]:.4f}  ({diff[i]:+.4f})", file=out)

            print(f"top {NUM_TOP_STATS} degradations", file=out)
            smallest_diffs = np.argsort(diff)[:NUM_TOP_STATS] # smallest is most negative, hence worst results
            for i in smallest_diffs:
                print(f"    {names[i]:12s} baseline: {base_dsc[i]:.4f}, run:{dsc_np[c, i]:.4f}  ({diff[i]:+.4f})", file=out)


    out_path = base_dir / "improvements_degradations_nsd.txt"
    
    with open(out_path, "w") as out:
        print(f"baseline: {baseline_file.parent.parent.name}\n\n", file=out)

        for c, file in enumerate(comparisons):
            diff = difference_nsd[c] # change vs baseline for this run

            print(f"{file.parent.parent.name} {40*'*'}", file=out)
            mean_change = diff.mean()
            num_improved = (diff > 0).sum()
            num_degraded = (diff < 0).sum()
            num_identical = (diff == 0).sum()
            print(f"mean change {mean_change:+.4f} | improved {num_improved} | worse {num_degraded} | unchanged {num_identical}", file=out)

            print(f"top {NUM_TOP_STATS} improvements", file=out)
            largest_diffs = np.argsort(diff)[::-1][:NUM_TOP_STATS] # largest is most positive, hence best results
            for i in largest_diffs:      
                print(f"    {names[i]:12s} baseline: {base_nsd[i]:.4f}, run: {nsd_np[c, i]:.4f}  ({diff[i]:+.4f})", file=out)

            print(f"top {NUM_TOP_STATS} degradations", file=out)
            smallest_diffs = np.argsort(diff)[:NUM_TOP_STATS] # smallest is most negative, hence worst results
            for i in smallest_diffs:
                print(f"    {names[i]:12s} baseline: {base_nsd[i]:.4f}, run: {nsd_np[c, i]:.4f}  ({diff[i]:+.4f})", file=out)
            
            
    plot_dir = base_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    for c, file in enumerate(comparisons):
        cfg = file.parent.parent.name
        plot_differences(difference_dsc[c], names, f"{d.as_posix().rstrip('/')} {cfg} DSC", plot_dir / f"dsc_{cfg}.png")
        plot_differences(difference_nsd[c], names, f"{d.as_posix().rstrip('/')} {cfg} NSD", plot_dir / f"nsd_{cfg}.png")