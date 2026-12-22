#!/usr/bin/env python3
"""Read-only runtime snapshot over a fixed SSH command, Python 3.8+.

This tool queries ROS master metadata, not ROS control services. It does not
import project code, register a node, publish, subscribe, or start robot tasks.
"""

import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys


ALLOWED_HOSTS = ("kuavo-upper", "kuavo-hand-lower")
SSH_TIMEOUT_SECONDS = 32

# Sent verbatim to python3 on the selected host. Keep this ASCII-only and do
# not interpolate CLI arguments into executable source or remote shell text.
REMOTE_PROBE_SCRIPT = r'''
import datetime
import json
import os
import socket
import xmlrpc.client

socket.setdefaulttimeout(4)
CALLER = "/course_read_only_runtime_probe"
REQUIRED_SERVICES = ("/arm_traj_change_mode", "/ik/two_arm_hand_pose_cmd_srv")
PARAMETERS = ("/robot_version", "/use_sim_time")
CATEGORIES = {
    "arm": ("arm",),
    "hand": ("hand", "claw", "gripper"),
    "head": ("head",),
    "ik": ("/ik", "inverse_kinematic"),
    "observation": ("camera", "image", "depth", "rgb", "joint_state",
                    "sensor", "observation", "vision", "object", "/tf"),
}

def names_and_nodes(entries):
    result = {}
    if not isinstance(entries, (list, tuple)):
        raise ValueError("invalid_master_resource_list")
    for item in entries:
        if (not isinstance(item, (list, tuple)) or len(item) != 2
                or not isinstance(item[0], str)
                or not isinstance(item[1], (list, tuple))
                or not all(isinstance(node, str) for node in item[1])):
            raise ValueError("invalid_master_resource_entry")
        result[item[0]] = sorted(set(item[1]))
    return result

def categories_for(name):
    lowered = name.lower()
    return [category for category, tokens in CATEGORIES.items()
            if any(token in lowered for token in tokens)]

def selected_topics(publishers, subscribers):
    result = {}
    for name in sorted(set(publishers) | set(subscribers)):
        categories = categories_for(name)
        if categories:
            result[name] = {"categories": categories,
                            "publishers": publishers.get(name, []),
                            "subscribers": subscribers.get(name, [])}
    return result

def selected_services(services):
    result = {}
    for name, providers in sorted(services.items()):
        categories = categories_for(name)
        if categories or name in REQUIRED_SERVICES:
            result[name] = {"categories": categories, "providers": providers}
    return result

result = {
    "schema_version": 1,
    "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "operation": "read_only_robot_runtime_probe",
    "robot_command_sent": False,
    "ros_control_services_invoked": False,
    "node_registered": False,
    "physical_verified": False,
    "master_uri": os.environ.get("ROS_MASTER_URI", "http://127.0.0.1:11311"),
    "ros_master": {"available": False, "error": None},
    "nodes": [],
    "topics": {},
    "services": {},
    "required_services": {
        name: {"registered": None, "providers": [], "registration_only": True}
        for name in REQUIRED_SERVICES
    },
    "parameters": {},
    "tcp_listeners": {
        "source": "/proc/net/tcp",
        "scope": "local_ipv4_listen_rows_only_no_port_connection",
        "ports": {"8887": {"listening": None, "local_addresses_hex": []},
                  "11311": {"listening": None, "local_addresses_hex": []}},
        "error": None,
    },
}

master = None
try:
    master = xmlrpc.client.ServerProxy(result["master_uri"], allow_none=True)
    code, message, state = master.getSystemState(CALLER)
    if code != 1 or not isinstance(state, (list, tuple)) or len(state) != 3:
        raise ValueError("master_state_unavailable")
    publishers, subscribers, services = [names_and_nodes(part) for part in state]
    result["nodes"] = sorted({node for resources in (publishers, subscribers, services)
                              for nodes in resources.values() for node in nodes})
    result["topics"] = selected_topics(publishers, subscribers)
    result["services"] = selected_services(services)
    result["required_services"] = {
        name: {"registered": bool(services.get(name)),
               "providers": services.get(name, []), "registration_only": True}
        for name in REQUIRED_SERVICES
    }
    result["ros_master"]["available"] = True
except Exception as exc:
    result["ros_master"]["error"] = type(exc).__name__

for name in PARAMETERS:
    entry = {"available": False, "value": None, "error": None}
    try:
        if master is None:
            raise RuntimeError("master_proxy_unavailable")
        code, message, value = master.getParam(CALLER, name)
        if code == 1:
            entry.update({"available": True, "value": value})
        else:
            entry["error"] = "parameter_not_available"
    except Exception as exc:
        entry["error"] = type(exc).__name__
    result["parameters"][name] = entry

try:
    with open("/proc/net/tcp", "r", encoding="ascii", errors="replace") as stream:
        for line in stream:
            fields = line.split()
            if len(fields) < 4 or fields[3] != "0A":
                continue
            address, separator, port_hex = fields[1].rpartition(":")
            if not separator:
                continue
            try:
                port = str(int(port_hex, 16))
            except ValueError:
                continue
            if port in result["tcp_listeners"]["ports"]:
                result["tcp_listeners"]["ports"][port]["local_addresses_hex"].append(address)
    for entry in result["tcp_listeners"]["ports"].values():
        entry["local_addresses_hex"] = sorted(set(entry["local_addresses_hex"]))
        entry["listening"] = bool(entry["local_addresses_hex"])
except Exception as exc:
    result["tcp_listeners"]["error"] = type(exc).__name__

print(json.dumps(result, sort_keys=True, allow_nan=False))
'''


def probe_robot_runtime(host="kuavo-hand-lower"):
    """Run the fixed metadata probe; a snapshot never proves motion readiness."""
    if host not in ALLOWED_HOSTS:
        raise ValueError("Host must be one of the two documented SSH aliases")
    report = {
        "schema_version": 1,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "operation": "read_only_robot_runtime_probe_over_ssh",
        "host_alias": host,
        "robot_command_sent": False,
        "ssh_connected": False,
        "snapshot_received": False,
        "ssh_returncode": None,
        "error": None,
        "remote": None,
    }
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6",
               host, "python3", "-"]
    try:
        completed = subprocess.run(
            command, input=REMOTE_PROBE_SCRIPT, text=True, encoding="utf-8",
            capture_output=True, timeout=SSH_TIMEOUT_SECONDS, check=False,
        )
    except subprocess.TimeoutExpired:
        report["error"] = "ssh_probe_timeout"
        return report
    except OSError as exc:
        report["error"] = "ssh_execution_failed:" + type(exc).__name__
        return report
    report["ssh_returncode"] = completed.returncode
    if completed.returncode != 0:
        report["error"] = "ssh_command_failed"
        report["ssh_stderr"] = (completed.stderr or "")[-2000:]
        return report
    report["ssh_connected"] = True
    try:
        remote = json.loads(completed.stdout)
        if (not isinstance(remote, dict)
                or remote.get("operation") != "read_only_robot_runtime_probe"
                or remote.get("robot_command_sent") is not False
                or not isinstance(remote.get("ros_master"), dict)
                or type(remote["ros_master"].get("available")) is not bool
                or not isinstance(remote.get("created_utc"), str)):
            raise ValueError("unexpected_remote_snapshot_schema")
    except (ValueError, TypeError):
        report["error"] = "invalid_remote_json_snapshot"
        return report
    report["remote"] = remote
    report["snapshot_received"] = True
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Read-only ROS master metadata snapshot; never sends robot actions")
    parser.add_argument("--host", choices=ALLOWED_HOSTS, default="kuavo-hand-lower")
    parser.add_argument("--output", required=True, help="New JSON path; never overwritten")
    args = parser.parse_args(argv)
    output = Path(args.output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        parser.error("Refusing to overwrite an existing output path")
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        stream = output.open("x", encoding="utf-8")
    except OSError as exc:
        parser.error("Cannot create new output file: " + type(exc).__name__)
    with stream:
        report = probe_robot_runtime(args.host)
        json.dump(report, stream, ensure_ascii=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(str(output))
    return 0 if report["snapshot_received"] else 1


if __name__ == "__main__":
    sys.exit(main())
