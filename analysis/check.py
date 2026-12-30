"""Regression checks for the specific claims in the report, offline and CPU only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.day9_metrics import prediction_stats, restoration_rows
from src.gradient_analysis import geometry


def read(key):
    return pd.read_csv("results/"+key+".csv")


def main():
    d=read("report/test").query("first=='replay10' and second=='base'")
    np.testing.assert_allclose(d.ppl_change_pct, [-35.68,-6.05], atol=.005)
    gains=read("day5/summary").query("language=='fa'").set_index("model").nll
    assert round(100*(gains.base-gains.replay10)/(gains.base-gains.replay0),2)==95.28
    _, layers=geometry(json.loads(Path("results/day6/history.json").read_text())["runs"])
    pd.testing.assert_frame_equal(layers,read("day6/tables/layers"),atol=1e-10)
    r=read("day9/restoration_blocks")
    for lang in ["fa","en"]:
        df=r[r.language==lang].drop(columns=["language","block","interaction"])
        assert len(df)==64
        rows, _=restoration_rows(lang,{k:df[k].to_numpy() for k in df})
        expected=read("day9/restoration").query("language==@lang").reset_index(drop=True)
        pd.testing.assert_frame_equal(pd.DataFrame(rows),expected,atol=1e-10)
    probes=read("day9/prediction_blocks").query("model=='replay0'")
    pilot=read("day10/pilot")
    assert len(probes)==64 and set(probes.block).isdisjoint(pilot.block)
    full=prediction_stats(probes.pred_full,probes.actual_full)
    assert (full["harmed"],full["alarms"],round(full["pearson"],3))==(44,0,.791)
    rank=json.loads(Path("results/report/ranking.json").read_text())
    assert rank["identical_harm"] and round(rank["auc"],3)==.959
    assert (rank["matched_wins"],rank["matched_pairs"],rank["overlap"])==(138,166,8)
    en=read("report/english")
    assert (en.risk>en.base).groupby(en.eos).sum().tolist()==[23,6,0]
    assert en.groupby("eos").size().tolist()==[25,26,13]
    print("Report checks passed.")


if __name__=="__main__":
    main()
