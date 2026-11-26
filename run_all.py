import json
import subprocess
import sys

DEVICE_DIR = "/data/local/tmp/vlm_test"

def run_adb(cmd_str, capture_err=False):
    full_cmd = f"export LD_LIBRARY_PATH={DEVICE_DIR}/lib && cd {DEVICE_DIR} && {cmd_str}"
    res = subprocess.run(["adb", "shell", full_cmd], stdout=subprocess.PIPE,
    stderr=subprocess.PIPE if capture_err else None, text=True)
    out_str = res.stdout.replace("\r", "").strip() if res.stdout else ""
    err_str = res.stderr.replace("\r", "").strip() if res.stderr else ""
    return res.returncode, out_str, err_str

print("\n=== Negative test: checking a non‑existent model directory ===")
ret, stdout, stderr = run_adb(f"./vlm_runner {DEVICE_DIR}/models/non_existent_model dummy.raw 100 100 dummy 'test'", capture_err=True)
if ret != 0 and "DIAGNOSTIC ERROR" in stderr:
    print(f"[SUCCESS] The binary correctly returned a non-zero code ({ret}) and diagnostics to stderr.\n")
else:
    print(f"[FAIL] Negative test failed! Code: {ret}, stderr: {stderr}\n")
    sys.exit(1)

with open("fixtures/fixtures_manifest.json", "r", encoding="utf-8") as f:
    prompts_map = {item["image_id"]: item["prompt"] for item in json.load(f)["fixtures"]}

with open("fixtures/input_manifest.json", "r", encoding="utf-8") as f:
    inputs = json.load(f)["inputs"]

models = [
    {"name": "OpenGVLab/InternVL3-1B", "dir": f"{DEVICE_DIR}/models/internvl3_int4"},
    {"name": "Qwen/Qwen3-VL-2B-Instruct", "dir": f"{DEVICE_DIR}/models/qwen3_vl_int4"}
]

reference_runs = []

print(f"=== Running image inference on 2 models ===")
for model in models:
    for inp in inputs:
        img_id = inp["image_id"]
        prompt = prompts_map[img_id]
        raw_file = f"{DEVICE_DIR}/fixtures/{inp['raw_file']}"
        h, w, _ = inp["shape"]

        print(f"-> Run {model['name']} on {img_id}...")
        cmd = f"./vlm_runner {model['dir']} {raw_file} {h} {w} '{img_id}' '{prompt}'"

        ret, stdout, stderr = run_adb(cmd, capture_err=False)
        if ret != 0:
            print(f"[FAIL] Inferencing error for{model['name']}:\n{stderr}", file=sys.stderr)
            sys.exit(ret)

        try:
            run_data = json.loads(stdout)
            run_data["model"] = model["name"]
            reference_runs.append(run_data)
            print(f"Answer: {run_data['response']}")
        except json.JSONDecodeError:
            print(f"[ERROR] Failed to parse JSON output for {model['name']}.", file=sys.stderr)
            print(f"--- STDOUT ---\n{stdout}", file=sys.stderr)
            print(f"--- STDERR ---\n{stderr}", file=sys.stderr)
            sys.exit(1)

output_payload = {"reference_runs": reference_runs}
with open("reference_outputs.json", "w", encoding="utf-8") as f:
    json.dump(output_payload, f, indent=2, ensure_ascii=False)

print("\n[SUCCESS] All 4 runs have been completed. The results have been saved in reference_outputs.json")