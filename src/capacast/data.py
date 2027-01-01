from pathlib import Path
import pandas as pd 

PROJECT_DIR = Path(__file__).parents[2]
DATA_DIR = PROJECT_DIR / "data" / "bitbrains" / "2013-8"

TRAIN_END = "2013-09-01"
VALID_END = "2013-09-06"

# vm 데이터 불러오기 
def load_vm(vm_id): 
    path = DATA_DIR / f"{vm_id}.csv"
    df = pd.read_csv(path, sep=";\t", engine="python")
    df.columns = df.columns.str.strip()
    df["time"] = pd.to_datetime(df["Timestamp [ms]"], unit="s")

    df = df.drop_duplicates(subset="time")
    df = df.sort_values("time")
    df = df.set_index("time")
    df = df[df["CPU cores"] > 0]

    cores = df["CPU cores"]
    total_mhz = df["CPU capacity provisioned [MHZ]"] # mhz 는 메가헤르츠 이며, cpu가 1초에 몆번 일하는지에 대한 단위. 
    used_mhz = df["CPU usage [MHZ]"]
    mhz_per_core = total_mhz / cores
    df["vcpu_needed"] = used_mhz / mhz_per_core

    used_kb = df["Memory usage [KB]"]
    df["mem_gb"] = used_kb / 1024 / 1024

    df["cores"] = df["CPU cores"]
    df["mem_alloc_gb"] = df["Memory capacity provisioned [KB]"] / 1024 / 1024

    small = df[["vcpu_needed", "mem_gb", "cores", "mem_alloc_gb"]]
    hourly = small.resample("1h").mean()

    return hourly

# 모든 vm 데이터 불러오기 
def load_all_vms(min_hours=700):
    all_vms = {}

    for vm_id in range(1, 1251):
        h = load_vm(vm_id)
        hours = h["vcpu_needed"].count()

        if hours >= min_hours:
            all_vms[vm_id] = h

    return all_vms