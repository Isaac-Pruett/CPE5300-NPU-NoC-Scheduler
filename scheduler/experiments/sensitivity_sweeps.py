
from pathlib import Path
import subprocess

# each entry needs to be in the form
# (run_name, config_dir, chip_profile_path)


sweeps = [

    # network bandwidth sweep

    {"sweep": "bandwidth", "name": "netsweep_bw10", "config_dir": "net_bw_10",
    "profile": "astra/configs/net_bw_10/chip_profile.json", "val": 10},

    {"sweep": "bandwidth", "name": "netsweep_bw25", "config_dir": "net_bw_25",
    "profile": "astra/configs/net_bw_25/chip_profile.json", "val": 25},

    {"sweep": "bandwidth", "name": "netsweep_bw50", "config_dir": "net_bw_50",
    "profile": "astra/configs/net_bw_50/chip_profile.json", "val": 50},

    {"sweep": "bandwidth", "name": "netsweep_bw100", "config_dir": "net_bw_100",
    "profile": "astra/configs/net_bw_100/chip_profile.json", "val": 100},

    {"sweep": "bandwidth", "name": "netsweep_bw200", "config_dir": "net_bw_200",
    "profile": "astra/configs/net_bw_200/chip_profile.json", "val": 200},

    {"sweep": "bandwidth", "name": "netsweep_bw400", "config_dir": "net_bw_400",
    "profile": "astra/configs/net_bw_400/chip_profile.json", "val": 400},

    {"sweep": "bandwidth", "name": "netsweep_bw800", "config_dir": "net_bw_800",
    "profile": "astra/configs/net_bw_800/chip_profile.json", "val": 800},

    {"sweep": "bandwidth", "name": "netsweep_bw1800", "config_dir": "net_bw_1800",
    "profile": "astra/configs/net_bw_1800/chip_profile.json", "val": 1800},


    # network latency

    {"sweep": "latency", "name": "latsweep_100", "config_dir": "net_lat_100",
    "profile": "astra/configs/net_lat_100/chip_profile.json", "val": 100},

    {"sweep": "latency", "name": "latsweep_500", "config_dir": "net_lat_500",
    "profile": "astra/configs/net_lat_500/chip_profile.json", "val": 500},

    {"sweep": "latency", "name": "latsweep_2000", "config_dir": "net_lat_2000",
    "profile": "astra/configs/net_lat_2000/chip_profile.json", "val": 2000},

    {"sweep": "latency", "name": "latsweep_10000", "config_dir": "net_lat_10000",
    "profile": "astra/configs/net_lat_10000/chip_profile.json", "val": 10000},

    {"sweep": "latency", "name": "latsweep_50000", "config_dir": "net_lat_50000",
    "profile": "astra/configs/net_lat_50000/chip_profile.json", "val": 50000},

    # network topology


    {"sweep": "topology", "name": "topo_Ring", "config_dir": "topo_Ring",
    "profile": "astra/configs/topo_Ring/chip_profile.json", "val": "Ring"},

    {"sweep": "topology", "name": "topo_Switch", "config_dir": "topo_Switch",
    "profile": "astra/configs/topo_Switch/chip_profile.json", "val": "Switch"},

    # HBM bandwidth

    {"sweep": "hbm", "name": "lowmem", "config_dir": "generic_8rank",
    "profile": "astra/configs/_chip_profiles/lowmem.json", "val": 0.5},

    {"sweep": "hbm", "name": "mem1", "config_dir": "generic_8rank",
    "profile": "astra/configs/_chip_profiles/mem1.json", "val": 1},

    {"sweep": "hbm", "name": "mem3", "config_dir": "generic_8rank",
    "profile": "astra/configs/_chip_profiles/mem3.json", "val": 3.35},

    {"sweep": "hbm", "name": "mem8", "config_dir": "generic_8rank",
    "profile": "astra/configs/_chip_profiles/mem8.json", "val": 8},

    {"sweep": "hbm", "name": "mem20", "config_dir": "generic_8rank",
    "profile": "astra/configs/_chip_profiles/mem20.json", "val": 20},

    # Prompt length

    {"sweep": "prompt_len", "name": "promptsweep_256", "config_dir": "generic_8rank",
    "profile": "astra/configs/generic_8rank/chip_profile.json", "val": 256, "prompt_len": 256},

    {"sweep": "prompt_len", "name": "promptsweep_512", "config_dir": "generic_8rank",
    "profile": "astra/configs/generic_8rank/chip_profile.json", "val": 512, "prompt_len": 512},

    {"sweep": "prompt_len", "name": "promptsweep_1024", "config_dir": "generic_8rank",
    "profile": "astra/configs/generic_8rank/chip_profile.json", "val": 1024, "prompt_len": 1024},

    {"sweep": "prompt_len", "name": "promptsweep_2048", "config_dir": "generic_8rank",
    "profile": "astra/configs/generic_8rank/chip_profile.json", "val": 2048, "prompt_len": 2048},

    {"sweep": "prompt_len", "name": "promptsweep_4096", "config_dir": "generic_8rank",
    "profile": "astra/configs/generic_8rank/chip_profile.json", "val": 4096, "prompt_len": 4096}


]

# net_bw_10, net_bw_25, net_bw_50, net_bw_100, net_bw_200, net_bw_400, net_bw_800, net_bw_1800

# net_lat_100, net_lat_500, net_lat_2000, net_lat_10000, net_lat_50000

# topo_Ring, topo_Switch

"""
for HMB sweep using this:

config_dir = generic_8rank   (same every time)
chip profiles: astra/configs/_chip_profiles/lowmem.json
               astra/configs/_chip_profiles/mem1.json
               astra/configs/_chip_profiles/mem3.json
               astra/configs/_chip_profiles/mem8.json
               astra/configs/_chip_profiles/mem20.json

"""


def run_one_sweep(name, config_dir, chip_profile):
    out = Path("results/raw") / name
    if out.exists():
        print(f"skip {name} (already exists)")
        return

    cmd = [
        "python", "-m", "astra.run",
        "--workload", "disaggregated-prefill-decode",
        "--config-dir", config_dir,
        "--policy", "none",
        "--chip-profile", chip_profile,
        "--output-dir", str(out),
    ]
    result = subprocess.run(cmd)
    print(f"{'done' if result.returncode == 0 else 'FAILED'} {name}")

    pass


def main():
    # run all sweeps
    for sweep in sweeps:
        run_one_sweep(sweep["name"], sweep["config_dir"], sweep["profile"])


if __name__ == "__main__":
    main()