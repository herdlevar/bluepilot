"""Configuration dataclass for the Maverick Continuous Self-Improving Flywheel."""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

DEFAULT_HOT_ROOT = Path(r"Y:\MaverickPilot")
DEFAULT_COLD_ROUTES_ROOT = Path(r"Z:\MaverickPilot\routes")
DEFAULT_NR200_URL = "http://192.168.86.58:8095"
DEFAULT_NR200_MDNS_URL = "http://nr200.local:8095"
DEFAULT_NR200_MESHNET_URL = "http://100.73.208.174:8095"
DEFAULT_GPU_LOCK_FILE = Path(r"C:\Users\Jared\Documents\Projects\wow-shorts-pipeline\config\gpu_work.lock")
DEFAULT_MINER_GUARD_DIR = Path(r"C:\Users\Jared\Documents\Projects\wow-shorts-pipeline\scripts")

DEFAULT_WA_MUTCD_CLASSES: tuple[str, ...] = (
  "stop_sign",
  "stop_ahead_w3_1",
  "traffic_light_red",
  "traffic_light_yellow",
  "traffic_light_green",
  "traffic_light_left",
  "speed_limit_sign",
  "vehicle_rear",
)


def _default_repo_root() -> Path:
  return Path(__file__).resolve().parents[1]


@dataclass
class FlywheelConfig:
  """Central configuration for all Maverick Flywheel host-side pipelines."""

  repo_root: Path = field(default_factory=_default_repo_root)
  hot_root: Path = field(default_factory=lambda: DEFAULT_HOT_ROOT)
  cold_routes_root: Path = field(default_factory=lambda: DEFAULT_COLD_ROUTES_ROOT)
  nr200_url: str = DEFAULT_NR200_URL
  nr200_mdns_url: str = DEFAULT_NR200_MDNS_URL
  nr200_meshnet_url: str = DEFAULT_NR200_MESHNET_URL
  comma_ip: str = "192.168.86.128"
  comma_user: str = "comma"
  control_center_port: int = 8095
  min_pull_voltage_v: float = 11.95
  min_push_voltage_v: float = 12.00
  rtx5080_worker_poll_s: int = 60
  rtx5080_auto_train_min_new: int = 20
  night_owl_start_hour: int = 0
  night_owl_start_minute: int = 30
  night_owl_end_hour: int = 6
  night_owl_end_minute: int = 30
  gpu_lock_file: Path = field(default_factory=lambda: DEFAULT_GPU_LOCK_FILE)
  miner_guard_dir: Path = field(default_factory=lambda: DEFAULT_MINER_GUARD_DIR)
  wa_mutcd_classes: tuple[str, ...] = DEFAULT_WA_MUTCD_CLASSES

  # Operational defaults shared across modules
  timezone_name: str = "America/Los_Angeles"
  ssh_timeout_s: float = 1.0
  device_realdata_dir: str = "/data/media/0/realdata"
  device_models_dir: str = "/data/media/0/models"
  device_osm_dir: str = "/data/media/0/osm"
  device_model_filename: str = "yolo11n_192x384_fp32.onnx"
  stage2_tl_model_filename: str = "stage2_tl_32x64_fp32.onnx"
  stage2_sl_model_filename: str = "stage2_sl_48x48_fp32.onnx"
  device_osm_filename: str = "maverick_stops.sqlite"
  min_approved_for_retrain: int = 40
  graduation_min_baseline_commit: str = ""
  upstream_remote: str = "origin"
  upstream_branch: str = "bp-current"
  fork_remote: str = "herdlevar"

  def __post_init__(self) -> None:
    self.repo_root = Path(self.repo_root)
    self.hot_root = Path(self.hot_root)
    self.cold_routes_root = Path(self.cold_routes_root)
    self.gpu_lock_file = Path(self.gpu_lock_file)
    self.miner_guard_dir = Path(self.miner_guard_dir)
    self.wa_mutcd_classes = tuple(self.wa_mutcd_classes)

  # --- Derived hot-SSD paths ---

  @property
  def db_path(self) -> Path:
    return self.hot_root / "flywheel.sqlite"

  @property
  def inbox_dir(self) -> Path:
    return self.hot_root / "inbox"

  @property
  def mined_dir(self) -> Path:
    return self.hot_root / "mined"

  @property
  def dataset_dir(self) -> Path:
    return self.hot_root / "dataset"

  @property
  def golden_dir(self) -> Path:
    return self.hot_root / "dataset" / "golden"

  @property
  def models_dir(self) -> Path:
    return self.hot_root / "models"

  @property
  def osm_dir(self) -> Path:
    return self.hot_root / "osm"

  @property
  def worktrees_dir(self) -> Path:
    return self.hot_root / "worktrees"

  @property
  def logs_dir(self) -> Path:
    return self.hot_root / "logs"

  @property
  def pending_archive_dir(self) -> Path:
    return self.hot_root / "routes_pending_archive"

  # --- Derived device paths & helpers ---

  @property
  def device_model_path(self) -> str:
    return f"{self.device_models_dir}/{self.device_model_filename}"

  @property
  def device_osm_path(self) -> str:
    return f"{self.device_osm_dir}/{self.device_osm_filename}"

  @property
  def comma_target(self) -> str:
    return f"{self.comma_user}@{self.comma_ip}"

  @property
  def class_to_id(self) -> dict[str, int]:
    return {name: idx for idx, name in enumerate(self.wa_mutcd_classes)}

  def to_dict(self) -> dict[str, Any]:
    return {
      "repo_root": str(self.repo_root),
      "hot_root": str(self.hot_root),
      "cold_routes_root": str(self.cold_routes_root),
      "pending_archive_dir": str(self.pending_archive_dir),
      "db_path": str(self.db_path),
      "nr200_url": self.nr200_url,
      "nr200_mdns_url": self.nr200_mdns_url,
      "nr200_meshnet_url": self.nr200_meshnet_url,
      "comma_ip": self.comma_ip,
      "comma_user": self.comma_user,
      "control_center_port": self.control_center_port,
      "min_pull_voltage_v": self.min_pull_voltage_v,
      "min_push_voltage_v": self.min_push_voltage_v,
      "rtx5080_worker_poll_s": self.rtx5080_worker_poll_s,
      "rtx5080_auto_train_min_new": self.rtx5080_auto_train_min_new,
      "night_owl_start_hour": self.night_owl_start_hour,
      "night_owl_start_minute": self.night_owl_start_minute,
      "night_owl_end_hour": self.night_owl_end_hour,
      "night_owl_end_minute": self.night_owl_end_minute,
      "timezone_name": self.timezone_name,
      "gpu_lock_file": str(self.gpu_lock_file),
      "miner_guard_dir": str(self.miner_guard_dir),
      "wa_mutcd_classes": list(self.wa_mutcd_classes),
      "device_model_path": self.device_model_path,
      "device_osm_path": self.device_osm_path,
      "stage2_tl_model_filename": self.stage2_tl_model_filename,
      "stage2_sl_model_filename": self.stage2_sl_model_filename,
      "graduation_min_baseline_commit": self.graduation_min_baseline_commit,
    }

  @classmethod
  def from_env(cls, **overrides: Any) -> FlywheelConfig:
    """Build config with optional environment-variable overrides."""
    kwargs: dict[str, Any] = {}
    if env_hot := os.environ.get("MAVERICK_FLYWHEEL_HOT_ROOT"):
      kwargs["hot_root"] = Path(env_hot)
    if env_cold := os.environ.get("MAVERICK_FLYWHEEL_COLD_ROOT"):
      kwargs["cold_routes_root"] = Path(env_cold)
    if env_nr200 := os.environ.get("MAVERICK_NR200_URL"):
      kwargs["nr200_url"] = env_nr200.rstrip("/")
    if env_mdns := os.environ.get("MAVERICK_NR200_MDNS_URL"):
      kwargs["nr200_mdns_url"] = env_mdns.rstrip("/")
    if env_mesh := os.environ.get("MAVERICK_NR200_MESHNET_URL"):
      kwargs["nr200_meshnet_url"] = env_mesh.rstrip("/")
    if env_poll := os.environ.get("MAVERICK_RTX5080_POLL_S"):
      kwargs["rtx5080_worker_poll_s"] = int(env_poll)
    if env_ip := os.environ.get("MAVERICK_COMMA_IP"):
      kwargs["comma_ip"] = env_ip
    if env_port := os.environ.get("MAVERICK_FLYWHEEL_PORT"):
      kwargs["control_center_port"] = int(env_port)
    if env_lock := os.environ.get("MAVERICK_GPU_LOCK_FILE"):
      kwargs["gpu_lock_file"] = Path(env_lock)
    if env_baseline := os.environ.get("MAVERICK_GRADUATION_MIN_BASELINE_COMMIT"):
      kwargs["graduation_min_baseline_commit"] = env_baseline.strip()
    kwargs.update(overrides)
    return cls(**kwargs)
