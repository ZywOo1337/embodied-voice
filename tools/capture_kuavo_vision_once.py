"""Two bounded, observation-only stages for the existing KUAVO camera/model.

Run each stage under a separate external timeout. This file does not import
the training project, ROS, robot SDKs, or any motion transport. An explicit
stage and a fresh /tmp/kuavo-course-after-standing-* directory are required.
Python 3.8 compatible. Camera/model parameters are deliberately frozen.
"""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time


DEVICE = "/dev/video18"
MODEL = Path("/home/leju_kuavo/kuavo_ros_application/src/kuavo_large_model/chess_upper/model/chess_blueyellow.pt")
PREFIX = "/tmp/kuavo-course-after-standing-"


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_report(path, report):
    path.write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print("COURSE_REPORT_JSON=" + json.dumps(report, ensure_ascii=True), flush=True)


def base_report(stage, output, context):
    return {
        "schema_version": 1, "stage": stage,
        "mode": "observation_only_after_standing",
        "context_from_operator": context,
        "head_pose_verified_by_this_script": False,
        "remote_output_directory": str(output),
        "started_at_utc": utc_now(),
        "robot_command_sent": False, "ros_called": False,
        "training_project_imported": False,
        "reliable_board_state_produced": False, "accuracy_computed": False,
    }


def save_image(cv2, path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError("image_write_failed_" + path.name)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}


def draw_grid(cv2, image):
    preview = image.copy()
    height, width = image.shape[:2]
    xmin, ymin = int(width * 0.37), int(height * 0.54)
    xmax, ymax = int(width * 0.58), int(height * 0.95)
    xs = [xmin, int(xmin + (xmax-xmin)*0.35), int(xmin + (xmax-xmin)*0.65), xmax]
    ys = [ymin, int(ymin + (ymax-ymin)*0.35), int(ymin + (ymax-ymin)*0.65), ymax]
    for x in xs:
        cv2.line(preview, (x, ymin), (x, ymax), (0, 255, 255), 1)
    for y in ys:
        cv2.line(preview, (xmin, y), (xmax, y), (0, 255, 255), 1)
    for row in range(3):
        for col in range(3):
            cv2.putText(preview, "r%dc%d" % (row+1, col+1),
                        (xs[col]+3, ys[row]+14), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (0, 255, 255), 1)
    cv2.putText(preview, "FIXED TRAINING ROI - NOT CALIBRATED",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return preview, {"bbox_xyxy": [xmin, ymin, xmax, ymax],
                     "x_boundaries": xs, "y_boundaries": ys,
                     "coordinate_space": "rot180_image_pixels",
                     "world_cell_mapping_verified": False,
                     "calibration_verified": False}


def capture(output, context):
    output.mkdir(exist_ok=False)
    report = base_report("capture", output, context)
    report.update({"device": DEVICE, "frames_requested": 8,
                   "frames_read_successfully": 0, "camera_opened": False,
                   "model_loaded": False,
                   "timestamp_basis": "software_receipt_not_hardware_exposure"})
    cap = None
    started = time.monotonic()
    try:
        fuser = shutil.which("fuser")
        if not fuser:
            raise RuntimeError("fuser_unavailable_occupancy_not_checked")
        occupancy = subprocess.run([fuser, DEVICE], capture_output=True, text=True, timeout=2)
        pids = [int(value) for value in occupancy.stdout.split() if value.isdigit()]
        report["visible_open_process_ids_before_capture"] = pids
        report["fuser_exit_code"] = occupancy.returncode
        report["occupancy_scope"] = "processes_visible_to_current_user"
        if pids or occupancy.returncode not in (0, 1):
            raise RuntimeError("camera_occupied_or_occupancy_check_failed")
        import cv2
        report["cv2_version"] = cv2.__version__
        cap = cv2.VideoCapture(DEVICE, cv2.CAP_V4L2)
        report["camera_opened"] = bool(cap.isOpened())
        if not cap.isOpened():
            raise RuntimeError("camera_open_failed")
        report["requested_format"] = {"fourcc": "MJPG", "width": 640, "height": 480, "fps": 30}
        report["set_format_return_values"] = {
            "fourcc": bool(cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))),
            "width": bool(cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)),
            "height": bool(cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)),
            "fps": bool(cap.set(cv2.CAP_PROP_FPS, 30)),
        }
        report["backend"] = cap.getBackendName() if hasattr(cap, "getBackendName") else "CAP_V4L2_requested"
        last = None
        for _ in range(8):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size:
                last = frame
                report["frames_read_successfully"] += 1
                report["last_frame_received_utc"] = utc_now()
        if last is None:
            raise RuntimeError("no_valid_frame")
        report["actual_frame_shape"] = list(last.shape)
        report["reported_fps"] = cap.get(cv2.CAP_PROP_FPS)
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        report["reported_fourcc"] = "".join(chr((fourcc >> (8*i)) & 255) for i in range(4))
        report["images"] = {"original": save_image(cv2, output/"original.png", last)}
        rotated = cv2.rotate(last, cv2.ROTATE_180)
        report["rotation_degrees"] = 180
        report["images"]["rot180"] = save_image(cv2, output/"rot180.png", rotated)
        grid, coordinates = draw_grid(cv2, rotated)
        report["fixed_roi"] = coordinates
        report["images"]["fixed_roi_grid"] = save_image(cv2, output/"fixed_roi_grid.png", grid)
        report["status"] = "bounded_snapshot_saved"
    except Exception as exc:
        report["status"] = "capture_failed"
        report["error_type"] = type(exc).__name__
        report["error"] = str(exc)[:1200]
    finally:
        if cap is not None:
            cap.release()
        report["capture_released"] = cap is not None
        report["total_wall_seconds"] = round(time.monotonic()-started, 6)
        report["finished_at_utc"] = utc_now()
        save_report(output/"capture.json", report)
    return 0 if report["status"] == "bounded_snapshot_saved" else 2


def block_network_and_installation(report):
    def deny_network(*args, **kwargs):
        report["network_attempts_blocked"] += 1
        raise OSError("network_disabled_for_offline_detector_smoke")
    socket.socket.connect = deny_network
    socket.socket.connect_ex = deny_network
    socket.create_connection = deny_network
    socket.getaddrinfo = deny_network
    original_popen = subprocess.Popen
    def guarded_popen(command, *args, **kwargs):
        text = " ".join(str(part) for part in command) if isinstance(command, (tuple, list)) else str(command)
        if any(token in text.lower() for token in ("pip install", "pip3 install", "-m pip", "uv pip", "conda install", "pip update", "pip upgrade", "apt install", "apt-get install")):
            report["installation_attempts_blocked"] += 1
            raise RuntimeError("dependency_installation_disabled_for_detector_smoke")
        return original_popen(command, *args, **kwargs)
    subprocess.Popen = guarded_popen


def detect(output, context):
    if not output.is_dir() or (output/"detection.json").exists():
        raise ValueError("detection_requires_existing_capture_and_new_result")
    report = base_report("detect", output, context)
    report.update({"camera_opened": False, "model_loaded": False,
                   "rotation_degrees": 180, "network_attempts_blocked": 0,
                   "installation_attempts_blocked": 0,
                   "prediction_parameters": {"device": "cpu", "conf": 0.25, "imgsz": 640, "verbose": False, "save": False}})
    os.environ["YOLO_CONFIG_DIR"] = str(output/"config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["XDG_CACHE_HOME"] = str(output/"cache")
    os.environ["TORCH_HOME"] = str(output/"torch_cache")
    block_network_and_installation(report)
    started = time.monotonic()
    try:
        source = json.loads((output/"capture.json").read_text(encoding="utf-8"))
        if source["status"] != "bounded_snapshot_saved":
            raise RuntimeError("capture_not_successful")
        report["source_image_last_frame_received_utc"] = source["last_frame_received_utc"]
        report["image_timestamp_basis"] = source["timestamp_basis"]
        report["source_image_sha256"] = digest(output/"original.png")
        if report["source_image_sha256"] != source["images"]["original"]["sha256"]:
            raise RuntimeError("source_image_hash_mismatch")
        if digest(output/"rot180.png") != source["images"]["rot180"]["sha256"]:
            raise RuntimeError("rotated_image_hash_mismatch")
        report["model_path"] = str(MODEL)
        report["model_sha256"] = digest(MODEL)
        report["model_bytes"] = MODEL.stat().st_size
        import cv2
        import torch
        torch.set_num_threads(2)
        from ultralytics import YOLO
        import ultralytics
        report["versions"] = {"cv2": cv2.__version__, "torch": torch.__version__, "ultralytics": ultralytics.__version__}
        image = cv2.imread(str(output/"rot180.png"))
        if image is None:
            raise RuntimeError("rotated_image_unreadable")
        load_started = time.monotonic()
        model = YOLO(str(MODEL))
        report["model_load_wall_seconds"] = round(time.monotonic()-load_started, 6)
        report["model_loaded"] = True
        report["model_class_names"] = {str(key): str(value) for key, value in model.names.items()}
        infer_started = time.monotonic()
        predictions = model.predict(source=image, device="cpu", conf=0.25, imgsz=640, verbose=False, save=False)
        report["prediction_call_wall_seconds"] = round(time.monotonic()-infer_started, 6)
        if len(predictions) != 1:
            raise RuntimeError("unexpected_prediction_count")
        prediction = predictions[0]
        report["raw_detections"] = []
        preview, coordinates = draw_grid(cv2, image)
        report["fixed_roi"] = coordinates
        if prediction.boxes is not None:
            for box, cls, score in zip(prediction.boxes.xyxy.cpu().tolist(), prediction.boxes.cls.cpu().tolist(), prediction.boxes.conf.cpu().tolist()):
                class_id = int(cls)
                class_name = str(model.names[class_id])
                report["raw_detections"].append({"xyxy_in_rotated_image": [float(value) for value in box], "class_id": class_id, "class_name": class_name, "confidence": float(score)})
                x1, y1, x2, y2 = [int(round(value)) for value in box]
                cv2.rectangle(preview, (x1, y1), (x2, y2), (40, 220, 40), 2)
                cv2.putText(preview, "%s %.2f" % (class_name, score), (x1, max(12, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 220, 40), 1)
        report["detection_count"] = len(report["raw_detections"])
        report["prediction_reported_speed_ms"] = dict(prediction.speed)
        report["preview"] = save_image(cv2, output/"detections.png", preview)
        report["status"] = "saved_image_detection_smoke_completed"
    except Exception as exc:
        report["status"] = "detector_smoke_failed"
        report["error_type"] = type(exc).__name__
        report["error"] = str(exc)[:1200]
    finally:
        report["total_wall_seconds"] = round(time.monotonic()-started, 6)
        report["finished_at_utc"] = utc_now()
        save_report(output/"detection.json", report)
    return 0 if report["status"] == "saved_image_detection_smoke_completed" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("capture", "detect"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--context", default="after_standing_pose_unverified_by_capture_tool")
    args = parser.parse_args()
    output = Path(args.output_dir)
    if not str(output).startswith(PREFIX) or output.parent != Path("/tmp") or not output.name[len(Path(PREFIX).name):]:
        raise ValueError("output_must_be_a_fresh_course_after_standing_tmp_directory")
    return capture(output, args.context) if args.stage == "capture" else detect(output, args.context)


if __name__ == "__main__":
    raise SystemExit(main())
