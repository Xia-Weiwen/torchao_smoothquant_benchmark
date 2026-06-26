import argparse
import csv
import io
import multiprocessing as mp
import os
import subprocess
import tempfile
import time

import torch
from transformers import AutoModel, AutoTokenizer

from smoothquant_utils import (
    apply_smoothquant,
    do_aoti_compile,
    do_aoti_compile_and_package,
    do_aoti_load_package,
    do_compile,
    inductor_config as config,
    optional_autocast,
)


argparser = argparse.ArgumentParser()
argparser.add_argument(
    "--model",
    type=str,
    default="xlm-roberta-base",
    choices=["xlm-roberta-base", "bert-large-uncased", "distilbert-base-uncased"],
)
argparser.add_argument(
    "--quant-mode",
    type=str,
    default="none",
    choices=["smooth-static", "smooth-dynamic", "none"],
)
argparser.add_argument("--autocast", action="store_true")
argparser.add_argument("--aoti", action="store_true", help="Use AOTInductor.")
argparser.add_argument(
    "--numa-aware-aoti",
    action="store_true",
    help="Compile one AOTI package in the parent process, then load it inside one worker per NUMA node.",
)
argparser.add_argument(
    "--socket-aware-aoti",
    action="store_true",
    help="Compile one AOTI package in the parent process, then load it inside one worker per socket.",
)
argparser.add_argument("--warmup", type=int, default=20)
argparser.add_argument("--active", type=int, default=50)
argparser.add_argument("--profile", action="store_true")
argparser.add_argument("--cores-per-instance", type=int, default=4)
argparser.add_argument(
    "--cpu-name",
    type=str,
    default="",
    help="CPU label to record in performance.csv",
)
args = argparser.parse_args()

if args.numa_aware_aoti and args.socket_aware_aoti:
    argparser.error("--numa-aware-aoti and --socket-aware-aoti are mutually exclusive.")
if (args.numa_aware_aoti or args.socket_aware_aoti) and not args.aoti:
    argparser.error("Socket- or NUMA-aware launch requires --aoti.")

if args.profile:
    config.cpp.enable_kernel_profile = True


available_cores = sorted(os.sched_getaffinity(0))
if not available_cores:
    raise RuntimeError("No CPU cores are available in the current affinity mask.")

log_path = "./benchmark_logs"
os.makedirs(log_path, exist_ok=True)
benchmark_tmp_dir = os.environ.get(
    "TORCHAO_BENCHMARK_TMPDIR",
    os.path.join(os.getcwd(), "benchmark_tmp"),
)
os.makedirs(benchmark_tmp_dir, exist_ok=True)
os.environ["TMPDIR"] = benchmark_tmp_dir
os.environ["TMP"] = benchmark_tmp_dir
os.environ["TEMP"] = benchmark_tmp_dir
tempfile.tempdir = benchmark_tmp_dir

AUTOCAST = args.autocast
encoder = args.model
tokenizer = AutoTokenizer.from_pretrained(encoder)
sentence_256 = (
    "The rapid advancement of artificial intelligence and machine learning technologies has fundamentally "
    "transformed the landscape of modern computing and business operations. Companies across various industries "
    "are increasingly investing in cloud infrastructure, data analytics platforms, and automated systems to "
    "enhance their competitive advantage and operational efficiency. These technological innovations have enabled "
    "organizations to process vast amounts of information in real-time, make data-driven decisions with "
    "unprecedented accuracy, and deliver personalized experiences to their customers at scale. However, the "
    "implementation of such sophisticated systems requires careful consideration of multiple factors including data "
    "privacy, security protocols, regulatory compliance, and ethical implications. Furthermore, the integration of "
    "these technologies demands significant organizational changes, including workforce training and development, "
    "process reengineering, and cultural adaptation to embrace digital transformation. Industry leaders emphasize "
    "that successful technology adoption goes beyond merely deploying new tools and platforms; it requires a "
    "holistic approach that aligns technology strategy with business objectives, fosters innovation culture, and "
    "creates sustainable long-term value for all key stakeholders while ensuring competitiveness."
)


def build_model_inputs():
    if args.model in ("bert-large-uncased", "distilbert-base-uncased"):
        query = tokenizer(
            sentence_256,
            return_tensors="pt",
            padding="max_length",
            max_length=256,
            truncation=True,
        )
    else:
        query = tokenizer(sentence_256, return_tensors="pt", padding=True)
    input_ids = query["input_ids"]
    attention_mask = query["attention_mask"]
    print("[info] input_ids shape:", input_ids.shape)
    return input_ids, attention_mask


def clone_model_inputs(model_inputs):
    return tuple(t.clone().contiguous() for t in model_inputs)


model_inputs = build_model_inputs()
model = AutoModel.from_pretrained(encoder)
model.eval()

if args.quant_mode != "none":
    model = apply_smoothquant(
        model,
        args.quant_mode,
        0.5,
        model_inputs,
        use_autocast=AUTOCAST,
        filter_fn=None,
    )


_infer = optional_autocast(lambda m, inp: m(*inp), AUTOCAST)
_compile = lambda m: do_compile(m, AUTOCAST)


def aoti_package_path():
    safe_model = args.model.replace("/", "_")
    package_dir = os.path.join(os.getcwd(), "performance_pt2")
    os.makedirs(package_dir, exist_ok=True)
    return os.path.join(
        package_dir,
        f"{safe_model}_quant_{args.quant_mode}_autocast_{args.autocast}.pt2",
    )


def aoti_compile_and_load(m):
    save_path = aoti_package_path()
    return do_aoti_compile(m, model_inputs, AUTOCAST, save_path)


def discover_topology_groups(allowed_cores, group_by):
    allowed = set(allowed_cores)
    group_to_cores = {}
    seen_physical_cores = set()
    covered = set()
    output = subprocess.check_output(
        ["lscpu", "-p=CPU,CORE,SOCKET,NODE"],
        text=True,
    )
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split(",")
        if len(fields) < 4:
            raise RuntimeError(f"Unexpected lscpu row: {raw_line}")
        cpu_id = int(fields[0])
        core_id = fields[1]
        socket_id = fields[2]
        node_id = fields[3] if fields[3] not in ("", "-") else socket_id
        group_id = socket_id if group_by == "socket" else node_id
        if cpu_id not in allowed:
            continue
        physical_core_key = (socket_id, core_id)
        if physical_core_key in seen_physical_cores:
            continue
        seen_physical_cores.add(physical_core_key)
        covered.add(cpu_id)
        group_to_cores.setdefault(int(group_id), []).append(cpu_id)
    missing = sorted(allowed - covered)
    if missing:
        raise RuntimeError(
            f"Failed to map allowed CPU IDs to {group_by} groups. Missing CPUs: {missing}"
        )
    return {group: sorted(cpu_ids) for group, cpu_ids in sorted(group_to_cores.items())}


def build_hierarchical_launch_plan(allowed_cores, group_by):
    group_to_cores = discover_topology_groups(allowed_cores, group_by)
    launch_plan = []
    global_inst_offset = 0
    used_num_cores = 0
    group_label = "socket" if group_by == "socket" else "NUMA node"
    for group_id, group_cores in group_to_cores.items():
        usable_cores = (len(group_cores) // args.cores_per_instance) * args.cores_per_instance
        if usable_cores == 0:
            continue
        if usable_cores != len(group_cores):
            dropped = group_cores[usable_cores:]
            print(
                f"[warn] {group_label} {group_id} has {len(group_cores)} allowed physical cores; "
                f"dropping leftover CPUs {dropped} to keep {args.cores_per_instance} cores per instance."
            )
        group_cores = group_cores[:usable_cores]
        instance_groups = [
            group_cores[i:i + args.cores_per_instance]
            for i in range(0, usable_cores, args.cores_per_instance)
        ]
        launch_plan.append(
            {
                "group_id": group_id,
                "group_cores": group_cores,
                "instance_groups": instance_groups,
                "instance_offset": global_inst_offset,
            }
        )
        global_inst_offset += len(instance_groups)
        used_num_cores += len(group_cores)
    if not launch_plan:
        raise RuntimeError(f"{group_label}-aware AOTI requested but no launch groups were created.")
    print(f"[info] {group_label}-aware launch plan:")
    for entry in launch_plan:
        print(
            f"  {group_label} {entry['group_id']}: {len(entry['group_cores'])} cores, "
            f"{len(entry['instance_groups'])} instances, "
            f"instance IDs {entry['instance_offset']}.."
            f"{entry['instance_offset'] + len(entry['instance_groups']) - 1}"
        )
    return launch_plan, used_num_cores, global_inst_offset


def get_log_file_path(inst_id):
    safe_model = args.model.replace("/", "_")
    return os.path.join(
        log_path,
        f"log_{safe_model}_{args.quant_mode}_autocast_{args.autocast}_inst_{inst_id}.txt",
    )


def run_benchmark(compiled_model, run_model_inputs, inst_id, core_list):
    log_file_path = get_log_file_path(inst_id)
    os.sched_setaffinity(os.getpid(), core_list)
    torch.set_num_threads(len(core_list))
    os.environ["OMP_NUM_THREADS"] = f"{len(core_list)}"
    for _ in range(args.warmup):
        _infer(compiled_model, run_model_inputs)
    t0 = time.time()
    for _ in range(args.active):
        _infer(compiled_model, run_model_inputs)
    elapsed = time.time() - t0
    rps = args.active / elapsed
    qlinear_per_iter_ms = None

    if args.profile:
        import re
        from collections import defaultdict

        mnk_re = re.compile(r"m(\d+)_?n(\d+)_?k(\d+)")
        profile_active = 6
        qlinear_totals_us = []

        def summarize_qlinear(prof, out_file):
            by_shape = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
            unshaped = defaultdict(lambda: [0.0, 0])
            for evt in prof.key_averages():
                name = evt.key
                total_us = float(evt.self_cpu_time_total)
                count = int(evt.count)
                match = mnk_re.search(name)
                if match:
                    shape = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
                    kind = "qlinear_kernel" if "qlinear" in name.lower() else "gemm_kernel"
                    by_shape[shape][kind][0] += total_us
                    by_shape[shape][kind][1] += count
                elif "qlinear" in name.lower():
                    unshaped[name][0] += total_us
                    unshaped[name][1] += count
                elif name.startswith("aoti_torch_cpu__linear_pointwise"):
                    unshaped[name][0] += total_us
                    unshaped[name][1] += count

            total_qlinear_us = 0.0
            lines = []
            lines.append("=" * 105)
            lines.append(f"QLINEAR / GEMM SUMMARY - Instance {inst_id} (grouped by M x N x K)")
            lines.append("=" * 105)
            lines.append(
                f"{'Shape (MxNxK)':<25} {'Kind':<20} {'Self CPU (ms)':>15} {'# Calls':>10} "
                f"{'avg/call (us)':>15} {'avg/iter (us)':>15}"
            )
            lines.append("-" * 105)
            for shape in sorted(by_shape.keys()):
                shape_str = f"{shape[0]}x{shape[1]}x{shape[2]}"
                for kind, (total_us, count) in sorted(by_shape[shape].items()):
                    avg_call = total_us / count if count else 0
                    avg_iter = total_us / profile_active
                    lines.append(
                        f"{shape_str:<25} {kind:<20} {total_us/1000:>15.3f} {count:>10} "
                        f"{avg_call:>15.2f} {avg_iter:>15.2f}"
                    )
                    total_qlinear_us += total_us
            if unshaped:
                lines.append("-" * 105)
                lines.append("Unshaped (dispatch / no MNK tag):")
                for name, (total_us, count) in sorted(unshaped.items(), key=lambda item: -item[1][0]):
                    avg_call = total_us / count if count else 0
                    avg_iter = total_us / profile_active
                    short_name = name if len(name) <= 50 else name[:47] + "..."
                    lines.append(
                        f"  {short_name:<50} {total_us/1000:>12.3f} ms  calls={count:<6} "
                        f"avg/call={avg_call:.2f} us  avg/iter={avg_iter:.2f} us"
                    )
                    total_qlinear_us += total_us
            lines.append("-" * 105)
            lines.append(
                f"Qlinear/GEMM Self CPU time: {total_qlinear_us/1000:.3f} ms "
                f"(avg {total_qlinear_us/1000/profile_active:.3f} ms/iter over {profile_active} active iters)"
            )
            text = "\n".join(lines)
            if inst_id == 0:
                print(text)
            out_file.write("\n" + text + "\n")
            qlinear_totals_us.append(total_qlinear_us)

        def trace_handler(prof):
            table = prof.key_averages().table(
                sort_by="self_cpu_time_total",
                row_limit=-1,
                max_name_column_width=300,
            )
            with open(log_file_path, "w") as out_file:
                out_file.write(table)
                summarize_qlinear(prof, out_file)
            if inst_id == 0:
                print(table)

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            schedule=torch.profiler.schedule(wait=2, warmup=2, active=profile_active),
            on_trace_ready=trace_handler,
        ) as prof:
            for _ in range(2 + 2 + profile_active):
                _infer(compiled_model, run_model_inputs)
                prof.step()

        if qlinear_totals_us:
            qlinear_per_iter_ms = (sum(qlinear_totals_us) / len(qlinear_totals_us)) / 1000 / profile_active

    with open(log_file_path, "a") as out_file:
        out_file.write(
            f"\nModel: {args.model}, input length: {run_model_inputs[0].shape[1]}, "
            f"quantization mode: {args.quant_mode}, autocast: {args.autocast}, aoti: {args.aoti}\n"
        )
        out_file.write(f"RPS: {round(rps, 2)}\n")
        if qlinear_per_iter_ms is not None:
            out_file.write(f"QLINEAR_PER_ITER_MS: {qlinear_per_iter_ms:.6f}\n")


def compile_in_parent(core_list):
    previous_affinity = sorted(os.sched_getaffinity(0))
    previous_threads = torch.get_num_threads()
    previous_kmp = os.environ.get("KMP_AFFINITY")
    previous_omp = os.environ.get("OMP_NUM_THREADS")
    os.environ["KMP_AFFINITY"] = f"granularity=fine,compact,1,{core_list[0]}"
    os.environ["OMP_NUM_THREADS"] = f"{len(core_list)}"
    torch.set_num_threads(len(core_list))
    os.sched_setaffinity(os.getpid(), core_list)
    try:
        torch._dynamo.reset()
        if args.aoti and (args.numa_aware_aoti or args.socket_aware_aoti):
            package_path = aoti_package_path()
            if os.path.exists(package_path):
                os.remove(package_path)
            do_aoti_compile_and_package(model, model_inputs, AUTOCAST, package_path)
            return package_path
        compiled_model = aoti_compile_and_load(model) if args.aoti else _compile(model)
        _infer(compiled_model, model_inputs)
        return compiled_model
    finally:
        os.sched_setaffinity(os.getpid(), previous_affinity)
        torch.set_num_threads(previous_threads)
        if previous_kmp is None:
            os.environ.pop("KMP_AFFINITY", None)
        else:
            os.environ["KMP_AFFINITY"] = previous_kmp
        if previous_omp is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = previous_omp


def run_group_worker(package_path, base_model_inputs, group_label, group_id, group_cores, instance_groups, instance_offset):
    os.sched_setaffinity(os.getpid(), group_cores)
    local_model_inputs = clone_model_inputs(base_model_inputs)
    compiled_model = do_aoti_load_package(package_path)
    processes = []
    previous_kmp = os.environ.get("KMP_AFFINITY", "")
    for local_inst_id, cores in enumerate(instance_groups):
        inst_id = instance_offset + local_inst_id
        os.environ["KMP_AFFINITY"] = f"granularity=fine,compact,1,{cores[0]}"
        process = mp.Process(
            target=run_benchmark,
            args=(compiled_model, local_model_inputs, inst_id, cores),
        )
        processes.append(process)
        process.start()
    os.environ["KMP_AFFINITY"] = previous_kmp
    for process in processes:
        process.join()
    failed = [process.pid for process in processes if process.exitcode != 0]
    if failed:
        raise RuntimeError(f"{group_label} worker {group_id} saw failed instance workers: {failed}")


print("Start benchmarking...")
if args.numa_aware_aoti or args.socket_aware_aoti:
    group_by = "socket" if args.socket_aware_aoti else "node"
    group_label = "socket" if group_by == "socket" else "NUMA node"
    launch_plan, used_num_cores, num_instances = build_hierarchical_launch_plan(available_cores, group_by)
    compile_cores = launch_plan[0]["instance_groups"][0]
    package_path = compile_in_parent(compile_cores)
    group_processes = []
    for entry in launch_plan:
        process = mp.Process(
            target=run_group_worker,
            args=(
                package_path,
                model_inputs,
                group_label,
                entry["group_id"],
                entry["group_cores"],
                entry["instance_groups"],
                entry["instance_offset"],
            ),
        )
        group_processes.append(process)
        process.start()
    for process in group_processes:
        process.join()
    failed = [process.pid for process in group_processes if process.exitcode != 0]
    if failed:
        raise RuntimeError(f"{group_label}-aware launch failed in group workers: {failed}")
else:
    num_instances = len(available_cores) // args.cores_per_instance
    if num_instances == 0:
        raise RuntimeError("Not enough available cores to create one benchmark instance.")
    used_num_cores = num_instances * args.cores_per_instance
    if used_num_cores != len(available_cores):
        print(
            f"[warn] {len(available_cores) - used_num_cores} allowed CPUs are unused because "
            f"{args.cores_per_instance} cores per instance was requested."
        )
    compile_cores = available_cores[:args.cores_per_instance]
    compiled_model = compile_in_parent(compile_cores)
    processes = []
    previous_kmp = os.environ.get("KMP_AFFINITY", "")
    for inst_id in range(num_instances):
        cores = [
            available_cores[j]
            for j in range(
                inst_id * args.cores_per_instance,
                (inst_id + 1) * args.cores_per_instance,
            )
        ]
        os.environ["KMP_AFFINITY"] = f"granularity=fine,compact,1,{cores[0]}"
        process = mp.Process(
            target=run_benchmark,
            args=(compiled_model, model_inputs, inst_id, cores),
        )
        processes.append(process)
        process.start()
    os.environ["KMP_AFFINITY"] = previous_kmp
    for process in processes:
        process.join()
    failed = [process.pid for process in processes if process.exitcode != 0]
    if failed:
        raise RuntimeError(f"Flat launch failed in instance workers: {failed}")

# Gather throughput data from all instance logs.
rps_list = []
qlinear_per_iter_ms_list = []
for inst_id in range(num_instances):
    log_file_path = get_log_file_path(inst_id)
    with open(log_file_path, "r") as log_file:
        lines = log_file.readlines()
    rps_line = [line for line in lines if line.startswith("RPS:")][0]
    rps_list.append(float(rps_line.strip().split("RPS:")[1]))
    ql_lines = [line for line in lines if line.startswith("QLINEAR_PER_ITER_MS:")]
    if ql_lines:
        qlinear_per_iter_ms_list.append(float(ql_lines[0].strip().split(":", 1)[1]))

total_rps = sum(rps_list)
print("=" * 20)
avg_qlinear_ms = ""
if qlinear_per_iter_ms_list:
    avg_qlinear_ms = sum(qlinear_per_iter_ms_list) / len(qlinear_per_iter_ms_list)

if args.socket_aware_aoti:
    csv_path = "performance_socket_aware_aoti.csv"
elif args.numa_aware_aoti:
    csv_path = "performance_numa_aware_aoti.csv"
else:
    csv_path = "performance.csv"
csv_fields = [
    "Cpu name",
    "Num cores",
    "Num instances",
    "Model",
    "Quantization method",
    "Autocast",
    "Aoti",
    "Total throughput (RPS)",
    "Avg throughput (RPS)",
    "Avg linear latency (ms)",
    "Throughput speedup",
    "Linear speedup",
]


def _bool_str(value):
    return "TRUE" if value else "FALSE"


if args.quant_mode == "none":
    quant_method_display = "BF16" if args.autocast else "FP32"
else:
    quant_method_display = (
        args.quant_mode + "-autocast" if args.autocast else args.quant_mode
    )


def _find_baseline_row():
    if not os.path.exists(csv_path):
        return None
    try:
        with open(csv_path, "r", newline="") as file_handle:
            for row in csv.DictReader(file_handle):
                if (
                    row.get("Cpu name") == args.cpu_name
                    and row.get("Num cores") == str(used_num_cores)
                    and row.get("Num instances") == str(num_instances)
                    and row.get("Model") == args.model
                    and row.get("Aoti") == _bool_str(args.aoti)
                    and row.get("Quantization method") == "FP32"
                ):
                    return row
    except Exception:
        return None
    return None


baseline = _find_baseline_row()
if quant_method_display == "FP32":
    throughput_speedup = "100.0%"
    linear_speedup = "100.0%" if avg_qlinear_ms != "" else ""
elif baseline is not None:
    try:
        baseline_total = float(baseline.get("Total throughput (RPS)") or 0)
        throughput_speedup = (
            f"{total_rps / baseline_total * 100:.1f}%"
            if baseline_total > 0
            else ""
        )
    except Exception:
        throughput_speedup = ""
    try:
        baseline_linear = float(baseline.get("Avg linear latency (ms)") or 0)
        if baseline_linear > 0 and avg_qlinear_ms != "" and avg_qlinear_ms > 0:
            linear_speedup = f"{baseline_linear / avg_qlinear_ms * 100:.1f}%"
        else:
            linear_speedup = ""
    except Exception:
        linear_speedup = ""
else:
    throughput_speedup = ""
    linear_speedup = ""

csv_row = {
    "Cpu name": args.cpu_name,
    "Num cores": used_num_cores,
    "Num instances": num_instances,
    "Model": args.model,
    "Quantization method": quant_method_display,
    "Autocast": _bool_str(args.autocast),
    "Aoti": _bool_str(args.aoti),
    "Total throughput (RPS)": round(total_rps, 2),
    "Avg throughput (RPS)": round(total_rps / num_instances, 2),
    "Avg linear latency (ms)": (round(avg_qlinear_ms, 3) if avg_qlinear_ms != "" else ""),
    "Throughput speedup": throughput_speedup,
    "Linear speedup": linear_speedup,
}
write_header = not os.path.exists(csv_path)
with open(csv_path, "a", newline="") as file_handle:
    writer = csv.DictWriter(file_handle, fieldnames=csv_fields)
    if write_header:
        writer.writeheader()
    writer.writerow(csv_row)

buffer = io.StringIO()
writer = csv.DictWriter(buffer, fieldnames=csv_fields)
writer.writeheader()
writer.writerow(csv_row)
print(buffer.getvalue(), end="")
print("=" * 20)

