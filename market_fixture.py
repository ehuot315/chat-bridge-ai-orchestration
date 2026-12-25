"""Create deterministic fictional two-ETF prices for offline software tests."""

import argparse
import csv
import math
import random
from datetime import date,timedelta
from pathlib import Path


def generate(path, observations=1000, seed=42):
    rng=random.Random(seed)
    qqq,spy=100.0,100.0
    current=date(2018,1,2)
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as file:
        writer=csv.writer(file)
        writer.writerow(["date","QQQ","SPY"])
        for _ in range(observations):
            while current.weekday()>=5:
                current+=timedelta(days=1)
            common=rng.gauss(0.0003,0.010)
            qqq*=math.exp(1.2*common+rng.gauss(0,0.006))
            spy*=math.exp(common+rng.gauss(0,0.004))
            writer.writerow([current.isoformat(),f"{qqq:.8f}",f"{spy:.8f}"])
            current+=timedelta(days=1)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--observations",type=int,default=1000)
    args=parser.parse_args()
    generate(args.output,args.observations)
