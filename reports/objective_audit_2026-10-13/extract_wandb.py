import glob, json, os, re, sys
import pandas as pd
from wandb.sdk.internal.datastore import DataStore
from wandb.proto import wandb_internal_pb2 as pb
W = "/scratch/hc3337/projects/autoregressive/wandb"
OUT = "/scratch/hc3337/projects/autoregressive/reports/train_log_csv"
for d in sorted(glob.glob(f"{W}/run-202610*")):
    cfg = open(f"{d}/files/config.yaml").read() if os.path.exists(f"{d}/files/config.yaml") else ""
    m = re.search(r"- (clean_v3_abl[a-zA-Z0-9_.-]*)", cfg)
    if not m or "qampari" not in m.group(1): continue
    name = m.group(1)
    f = glob.glob(f"{d}/*.wandb")[0]
    ds = DataStore(); ds.open_for_scan(f)
    rows = []
    while True:
        try: data = ds.scan_data()
        except Exception as e: print(name, "scan stop", e); break
        if data is None: break
        r = pb.Record(); r.ParseFromString(data)
        if r.WhichOneof("record_type") != "history": continue
        row = {}
        for it in r.history.item:
            k = it.key or "/".join(it.nested_key)
            try: row[k] = json.loads(it.value_json)
            except Exception: row[k] = it.value_json
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/{name}.csv", index=False)
    print(name, os.path.basename(d), df.shape)
