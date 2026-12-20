from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

ROOT = Path("data/raw/2024")
rows, colours = [], {}

for race in sorted(ROOT.glob("*/*_Race")):
    try:
        w = pd.read_csv(race / "weather.csv")
        res = pd.read_csv(race / "session_result.csv")
        drv = pd.read_csv(race / "drivers.csv")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        continue
    gp = race.parent.name.split("_", 1)[1].replace("_", " ")
    temp = w["track_temperature"].mean()
    df = res.merge(drv[["driver_number", "team_name", "team_colour"]], on="driver_number")
    df = df.dropna(subset=["position"])
    for _, r in df.drop_duplicates("team_name").iterrows():
        colours[r["team_name"]] = "#" + str(r["team_colour"])
    team = df.groupby("team_name")["position"].mean().reset_index()
    team["gp"], team["track_temp"] = gp, temp
    rows.append(team)

data = pd.concat(rows, ignore_index=True)

wyniki = []
for t, g in data.groupby("team_name"):
    rho, p_s = spearmanr(g["track_temp"], g["position"])
    r, p_p = pearsonr(g["track_temp"], g["position"])
    wyniki.append({"zespol": t, "n": len(g), "spearman": rho, "p_spearman": p_s, "pearson": r, "p_pearson": p_p})
wyniki = pd.DataFrame(wyniki).sort_values("spearman").round(3)
print(wyniki.to_string(index=False))

print("\nTemperatura toru per wyścig:")
print(data.groupby("gp", sort=False)["track_temp"].first().round(1).to_string())

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(wyniki["zespol"], wyniki["spearman"], color=[colours.get(t, "grey") for t in wyniki["zespol"]])
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Spearman ρ (temp. toru vs śr. pozycja)")
ax.set_title("F1 2024: korelacja temperatury toru z wynikiem zespołu\n(ρ < 0 → w upale lepsze pozycje)")
plt.tight_layout()
plt.savefig("korelacja_temp_zespoly.png", dpi=150)

teams = sorted(data["team_name"].unique())
fig, axes = plt.subplots(2, 5, figsize=(18, 7), sharex=True, sharey=True)
for ax, t in zip(axes.flat, teams):
    g = data[data["team_name"] == t]
    ax.scatter(g["track_temp"], g["position"], color=colours.get(t, "grey"))
    rho = wyniki.loc[wyniki["zespol"] == t, "spearman"].iloc[0]
    ax.set_title(f"{t} (ρ={rho:.2f})", fontsize=10)
axes.flat[0].invert_yaxis()
for ax in axes[-1]:
    ax.set_xlabel("Temp. toru [°C]")
for ax in axes[:, 0]:
    ax.set_ylabel("Śr. pozycja")
plt.tight_layout()
plt.savefig("scatter_temp_zespoly.png", dpi=150)
plt.show()
