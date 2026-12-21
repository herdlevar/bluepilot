"""CPU-only Hard-Case Miner & Cap'n Proto `rlog.zst` Decoder for Maverick Flywheel.

Runs the active Stage-1 ONNX detector (`bluepilot.selfdrive.anticipate.vision_daemon`),
offline Washington OSM spatial anchor (`map_anchor`), and `AnticipatePlanner` over
each synced driving segment (strictly CPU-only — never contends with RTX 5080 or
Doomsday miner), extracting PNG keyframes and metadata for 7 hard-case triggers:

  1. `gas_override` — driver pressed gas during active pre-coast/braking/hold.
  2. `osm_hit_vision_miss` — OSM mapped stop/signal ahead (<=120 m) unconfirmed by
     vision down to <=70 m (captures WA night glare, rain, fog, tree occlusion).
  3. `unmapped_vision_hit` — vision locked a stop sign with no OSM anchor within 180 m.
  4. `yellow_transition` — traffic light entered YELLOW or planner entered YELLOW_COMMIT.
  5. `borderline_or_hard_negative` — confidence in [0.20, 0.45] or traffic-light hit
     far from any mapped OSM signal (surfaces OM-3 markers, mailboxes, glare traps).
  6. `regen_ceiling_friction` — Maverick Hybrid HV SOC >= 72% while friction braking
     or high deceleration (`a_ego <= -1.6 m/s^2`).
  7. `weather_slip_event` — `carState.espActive` or FWD wheel slip during approach.

Segments containing >= 1 hard case are archived to cold storage (`Z:\\MaverickPilot\\routes\\`
or `/data/cold_routes`), gracefully staging into hot `routes_pending_archive/` if USB `E:`
is momentarily offline; boring straight-highway segments are logged and pruned.
"""

from __future__ import annotations

import argparse
import bz2
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
import json
import logging
import math
from pathlib import Path
import shutil
import struct
import tempfile
import threading
from typing import Any
import zlib

import numpy as np

from bluepilot.selfdrive.anticipate.map_anchor import MapAnchorTracker, OsmSpatialIndex
from bluepilot.selfdrive.anticipate.planner import AnticipatePlanner
from bluepilot.selfdrive.anticipate.replay_bench import (
  DEFAULT_FRAME_HEIGHT,
  DEFAULT_FRAME_WIDTH,
  METERS_PER_MILE,
  RealRouteLoader,
  ReplayFrame,
)
from bluepilot.selfdrive.anticipate.types import (
  AnticipateDecision,
  AnticipateStateCode,
  EgoState,
  HybridRegenConfig,
  MapAnchor,
  RegenProfile,
  StopKind,
  TrafficLightState,
  VisionDetection,
  WatchdogMode,
)
from bluepilot.selfdrive.anticipate.vision_daemon import (
  COMMA4_STAGE1_INPUT_HW,
  HealthSnapshot,
  SignVisionPipeline,
  Stage1Config,
  Stage1Detector,
  Stage2CropClassifier,
)
from flywheel.config import FlywheelConfig
from flywheel.storage import FlywheelDB, ensure_directories

logger = logging.getLogger(__name__)

REASON_GAS_OVERRIDE = "gas_override"
REASON_OSM_HIT_VISION_MISS = "osm_hit_vision_miss"
REASON_UNMAPPED_VISION_HIT = "unmapped_vision_hit"
REASON_YELLOW_TRANSITION = "yellow_transition"
REASON_BORDERLINE_HARD_NEG = "borderline_or_hard_negative"
REASON_REGEN_CEILING_FRICTION = "regen_ceiling_friction"
REASON_WEATHER_SLIP_EVENT = "weather_slip_event"
REASON_SAFETY_INVARIANT_TRIP = "safety_invariant_trip"

VALID_MINE_REASONS: frozenset[str] = frozenset(
  {
    REASON_GAS_OVERRIDE,
    REASON_OSM_HIT_VISION_MISS,
    REASON_UNMAPPED_VISION_HIT,
    REASON_YELLOW_TRANSITION,
    REASON_BORDERLINE_HARD_NEG,
    REASON_REGEN_CEILING_FRICTION,
    REASON_WEATHER_SLIP_EVENT,
    REASON_SAFETY_INVARIANT_TRIP,
  }
)

_ACTIONABLE_OSM_KINDS: frozenset[StopKind] = frozenset(
  {
    StopKind.STOP_SIGN,
    StopKind.TRAFFIC_SIGNAL,
    StopKind.RAILWAY_CROSSING,
  }
)

# Exact openpilot/ford-op opendbc car.capnp field ordinals used as a clean fallback
# when `opendbc_repo/opendbc/car/car.capnp` is not checked out alongside `openpilot/cereal/`.
_FALLBACK_CAR_CAPNP_SCHEMA = """using Cxx = import "/include/c++.capnp";
$Cxx.namespace("cereal");

@0x8e2af1e708af8b8d;

struct OnroadEventDEPRECATED @0x9b1657f34caf3ad3 {
  name @0 :EventName;
  enable @1 :Bool;
  noEntry @2 :Bool;
  warning @3 :Bool;
  userDisable @4 :Bool;
  softDisable @5 :Bool;
  immediateDisable @6 :Bool;
  preEnable @7 :Bool;
  permanent @8 :Bool;
  overrideLateral @10 :Bool;
  overrideLongitudinal @9 :Bool;
  enum EventName @0xbaa8c5d505f727de {
    canError @0;
  }
}

struct CarState {
  canValid @26 :Bool;
  canTimeout @40 :Bool;
  canErrorCounter @48 :UInt32;
  cumLagMs @50 :Float32;
  vEgo @1 :Float32;
  aEgo @16 :Float32;
  vEgoRaw @17 :Float32;
  vEgoCluster @44 :Float32;
  vCruise @53 :Float32;
  vCruiseCluster @54 :Float32;
  yawRate @22 :Float32;
  standstill @18 :Bool;
  wheelSpeeds @2 :WheelSpeeds;
  gasPressed @4 :Bool;
  brakePressed @6 :Bool;
  regenBraking @45 :Bool;
  parkingBrake @39 :Bool;
  brakeHoldActive @38 :Bool;
  steeringAngleDeg @7 :Float32;
  steeringAngleOffsetDeg @37 :Float32;
  steeringRateDeg @15 :Float32;
  steeringTorque @8 :Float32;
  steeringTorqueEps @27 :Float32;
  steeringPressed @9 :Bool;
  steeringDisengage @58 :Bool;
  steerFaultTemporary @35 :Bool;
  steerFaultPermanent @36 :Bool;
  invalidLkasSetting @55 :Bool;
  stockAeb @30 :Bool;
  stockLkas @59 :Bool;
  stockFcw @31 :Bool;
  espDisabled @32 :Bool;
  accFaulted @42 :Bool;
  carFaultedNonCritical @47 :Bool;
  espActive @51 :Bool;
  vehicleSensorsInvalid @52 :Bool;
  lowSpeedAlert @56 :Bool;
  blockPcmEnable @60 :Bool;
  carNotReady @61 :Bool;
  cruiseState @10 :CruiseState;
  gearShifter @14 :GearShifter;
  buttonEvents @11 :List(ButtonEvent);
  buttonEnable @57 :Bool;
  leftBlinker @20 :Bool;
  rightBlinker @21 :Bool;
  genericToggle @23 :Bool;
  doorOpen @24 :Bool;
  seatbeltUnlatched @25 :Bool;
  leftBlindspot @33 :Bool;
  rightBlindspot @34 :Bool;
  fuelGauge @41 :Float32;
  charging @43 :Bool;

  struct WheelSpeeds {
    fl @0 :Float32;
    fr @1 :Float32;
    rl @2 :Float32;
    rr @3 :Float32;
  }

  struct CruiseState {
    enabled @0 :Bool;
    speed @1 :Float32;
    speedCluster @6 :Float32;
    available @2 :Bool;
    standstill @4 :Bool;
    nonAdaptive @5 :Bool;
    deprecated :group {
      speedOffset @3 :Float32;
    }
  }

  enum GearShifter {
    unknown @0;
    park @1;
    drive @2;
    neutral @3;
    reverse @4;
    sport @5;
    low @6;
    brake @7;
    eco @8;
    manumatic @9;
  }

  struct ButtonEvent {
    pressed @0 :Bool;
    type @1 :Type;
    enum Type {
      unknown @0;
      leftBlinker @1;
      rightBlinker @2;
      accelCruise @3;
      decelCruise @4;
      cancel @5;
      lkas @6;
      altButton2 @7;
      mainCruise @8;
      setCruise @9;
      resumeCruise @10;
      gapAdjustCruise @11;
    }
  }

  deprecated :group {
    errors @0 :List(OnroadEventDEPRECATED.EventName);
    gas @3 :Float32;
    brake @5 :Float32;
    brakeLights @19 :Bool;
    steeringRateLimited @29 :Bool;
    canMonoTimes @12 :List(UInt64);
    canRcvTimeout @49 :Bool;
    events @13 :List(OnroadEventDEPRECATED);
    clutchPressed @28 :Bool;
    engineRpm @46 :Float32;
  }
}

struct RadarData @0x888ad6581cf0aacb {
  errors @3 :Error;
  points @1 :List(RadarPoint);

  struct Error {
    canError @0 :Bool;
    radarFault @1 :Bool;
    wrongConfig @2 :Bool;
    radarUnavailableTemporary @3 :Bool;
  }

  struct RadarPoint {
    trackId @0 :UInt64;
    dRel @1 :Float32;
    yRel @2 :Float32;
    vRel @3 :Float32;
    deprecated :group {
      aRel @4 :Float32;
      yvRel @5 :Float32;
      measured @6 :Bool;
    }
  }

  enum ErrorDEPRECATED {
    canError @0;
    fault @1;
    wrongConfig @2;
  }

  deprecated :group {
    canMonoTimes @2 :List(UInt64);
    errors @0 :List(ErrorDEPRECATED);
  }
}

struct CarControl {
  enabled @0 :Bool;
  latActive @11 :Bool;
  longActive @12 :Bool;
  actuators @6 :Actuators;
  leftBlinker @15 :Bool;
  rightBlinker @16 :Bool;
  orientationNED @13 :List(Float32);
  angularVelocity @14 :List(Float32);
  currentCurvature @17 :Float32;
  driverMonitoringEscalation @18 :Bool;
  cruiseControl @4 :CruiseControl;
  hudControl @5 :HUDControl;

  struct Actuators {
    torque @2 :Float32;
    steeringAngleDeg @3 :Float32;
    curvature @7 :Float32;
    accel @4 :Float32;
    longControlState @5 :LongControlState;
    gas @0 :Float32;
    brake @1 :Float32;
    torqueOutputCan @8 :Float32;
    speed @6 :Float32;
    enum LongControlState @0xe40f3a917d908282 {
      off @0;
      pid @1;
      stopping @2;
      starting @3;
    }
  }

  struct CruiseControl {
    cancel @0 :Bool;
    resume @1 :Bool;
    override @4 :Bool;
    deprecated :group {
      speedOverride @2 :Float32;
      accelOverride @3 :Float32;
    }
  }

  struct HUDControl {
    speedVisible @0 :Bool;
    setSpeed @1 :Float32;
    lanesVisible @2 :Bool;
    leadVisible @3 :Bool;
    visualAlert @4 :VisualAlert;
    rightLaneVisible @6 :Bool;
    leftLaneVisible @7 :Bool;
    rightLaneDepart @8 :Bool;
    leftLaneDepart @9 :Bool;
    leadDistanceBars @10 :Int8;
    audibleAlert @5 :AudibleAlert;
    enum VisualAlert {
      none @0;
      fcw @1;
      steerRequired @2;
      brakePressed @3;
      wrongGear @4;
      seatbeltUnbuckled @5;
      speedTooHigh @6;
      ldw @7;
    }
    enum AudibleAlert {
      none @0;
      engage @1;
      disengage @2;
      refuse @3;
      warningSoft @4;
      warningImmediate @5;
      prompt @6;
      promptRepeat @7;
      promptDistracted @8;
    }
  }

  deprecated :group {
    gas @1 :Float32;
    brake @2 :Float32;
    steeringTorque @3 :Float32;
    active @7 :Bool;
    roll @8 :Float32;
    pitch @9 :Float32;
    actuatorsOutput @10 :Actuators;
  }
}

struct CarOutput {
  actuatorsOutput @0 :CarControl.Actuators;
}

struct CarParams {
  brand @0 :Text;
  carFingerprint @1 :Text;
  fuzzyFingerprint @55 :Bool;
  notCar @66 :Bool;
  pcmCruise @3 :Bool;
  flags @64 :UInt32;
  alphaLongitudinalAvailable @71 :Bool;
  minEnableSpeed @7 :Float32;
  minSteerSpeed @8 :Float32;
  steerAtStandstill @77 :Bool;
  safetyConfigs @62 :List(SafetyConfig);
  alternativeExperience @65 :Int16;
  maxLateralAccel @68 :Float32;
  autoResumeSng @69 :Bool;
  wheelbase @18 :Float32;
  centerToFront @19 :Float32;
  steerRatio @20 :Float32;
  rotationalInertiaPerMass @22 :Float32;
  tireStiffnessFactor @72 :Float32;
  tireStiffnessFrontPerMass @23 :Float32;
  tireStiffnessRearPerMass @24 :Float32;
  longitudinalTuning @25 :LongitudinalPIDTuning;
  lateralTuning :union {
    pid @26 :LateralPIDTuning;
    indiDEPRECATED @27 :LateralINDITuningDEPRECATED;
    lqrDEPRECATED @40 :LateralLQRTuningDEPRECATED;
    torque @67 :LateralTorqueTuning;
  }
  steerLimitTimer @47 :Float32;
  steerControlType @34 :SteerControlType;
  radarUnavailable @35 :Bool;
  stopAccel @60 :Float32;
  steerActuatorDelay @36 :Float32;
  longitudinalActuatorDelay @58 :Float32;
  openpilotLongitudinalControl @37 :Bool;
  carVin @38 :Text;
  dashcamOnly @41 :Bool;
  passive @73 :Bool;
  transmissionType @43 :TransmissionType;
  carFw @44 :List(CarFw);
  radarDelay @74 :Float32;
  fingerprintSource @49 :FingerprintSource;
  networkLocation @50 :NetworkLocation;
  wheelSpeedFactor @63 :Float32;
  secOcRequired @75 :Bool;
  secOcKeyAvailable @76 :Bool;

  struct SafetyConfig {
    safetyModel @0 :SafetyModel;
    safetyParam @3 :UInt16;
    deprecated :group {
      safetyParam @1 :Int16;
      safetyParam2 @2 :UInt32;
    }
  }

  struct LateralParams {
    torqueBP @0 :List(Int32);
    torqueV @1 :List(Int32);
  }

  struct LateralPIDTuning {
    kpBP @0 :List(Float32);
    kpV @1 :List(Float32);
    kiBP @2 :List(Float32);
    kiV @3 :List(Float32);
    kf @4 :Float32;
  }

  struct LateralTorqueTuning {
    friction @3 :Float32;
    steeringAngleDeadzoneDeg @5 :Float32;
    latAccelFactor @6 :Float32;
    latAccelOffset @7 :Float32;
    deprecated :group {
      useSteeringAngle @0 :Bool;
      kp @1 :Float32;
      ki @2 :Float32;
      kf @4 :Float32;
      kd @8 :Float32;
    }
  }

  struct LongitudinalPIDTuning {
    kiBP @2 :List(Float32);
    kiV @3 :List(Float32);
    deprecated :group {
      kf @6 :Float32;
      deadzoneBP @4 :List(Float32);
      deadzoneV @5 :List(Float32);
      kpBP @0 :List(Float32);
      kpV @1 :List(Float32);
    }
  }

  struct LateralINDITuningDEPRECATED {
    outerLoopGainBP @4 :List(Float32);
    outerLoopGainV @5 :List(Float32);
    innerLoopGainBP @6 :List(Float32);
    innerLoopGainV @7 :List(Float32);
    timeConstantBP @8 :List(Float32);
    timeConstantV @9 :List(Float32);
    actuatorEffectivenessBP @10 :List(Float32);
    actuatorEffectivenessV @11 :List(Float32);
    deprecated :group {
      outerLoopGain @0 :Float32;
      innerLoopGain @1 :Float32;
      timeConstant @2 :Float32;
      actuatorEffectiveness @3 :Float32;
    }
  }

  struct LateralLQRTuningDEPRECATED {
    scale @0 :Float32;
    ki @1 :Float32;
    dcGain @2 :Float32;
    a @3 :List(Float32);
    b @4 :List(Float32);
    c @5 :List(Float32);
    k @6 :List(Float32);
    l @7 :List(Float32);
  }

  enum SafetyModel {
    silent @0;
    hondaNidec @1;
    toyota @2;
    elm327 @3;
    gm @4;
    hondaBoschGiraffe @5;
    ford @6;
    cadillac @7;
    hyundai @8;
    chrysler @9;
    tesla @10;
    subaru @11;
    gmPassive @12;
    mazda @13;
    nissan @14;
    volkswagen @15;
    toyotaIpas @16;
    allOutput @17;
    gmAscm @18;
    noOutput @19;
    hondaBosch @20;
    volkswagenPq @21;
    subaruPreglobal @22;
    hyundaiLegacy @23;
    hyundaiCommunity @24;
    volkswagenMlb @25;
    hongqi @26;
    body @27;
    hyundaiCanfd @28;
    volkswagenMqbEvo @29;
    chryslerCusw @30;
    psa @31;
    fcaGiorgio @32;
    rivian @33;
    volkswagenMeb @34;
    byd @35;
    volvo @36;
    bmw @37;
    mg @38;
  }

  enum SteerControlType {
    torque @0;
    angle @1;
    curvature @2;
  }

  enum TransmissionType {
    unknown @0;
    automatic @1;
    manual @2;
    direct @3;
    cvt @4;
  }

  struct CarFw {
    ecu @0 :Ecu;
    fwVersion @1 :Data;
    address @2 :UInt32;
    subAddress @3 :UInt8;
    responseAddress @4 :UInt32;
    request @5 :List(Data);
    brand @6 :Text;
    bus @7 :UInt8;
    logging @8 :Bool;
    obdMultiplexing @9 :Bool;
  }

  enum Ecu {
    eps @0;
    abs @1;
    fwdRadar @2;
    fwdCamera @3;
    engine @4;
    unknown @5;
    dsu @6;
    parkingAdas @7;
    transmission @8;
    srs @9;
    gateway @10;
    hud @11;
    combinationMeter @12;
    vsa @13;
    programmedFuelInjection @14;
    electricBrakeBooster @15;
    shiftByWire @16;
    debug @17;
    hybrid @18;
    adas @19;
    hvac @20;
    cornerRadar @21;
    epb @22;
    telematics @23;
    body @24;
  }

  enum FingerprintSource {
    can @0;
    fw @1;
    fixed @2;
  }

  enum NetworkLocation {
    fwdCamera @0;
    gateway @1;
  }

  deprecated :group {
    mass @17 :Float32;
    steerRatioRear @21 :Float32;
    lateralParams @48 :LateralParams;
    enableGasInterceptor @2 :Bool;
    enableCamera @4 :Bool;
    enableApgs @6 :Bool;
    steerLimitAlert @28 :Bool;
    steerRateCost @33 :Float32;
    isPandaBlack @39 :Bool;
    hasStockCamera @57 :Bool;
    safetyParam @10 :Int16;
    safetyModel @9 :SafetyModel;
    safetyModelPassive @42 :SafetyModel = silent;
    minSpeedCan @51 :Float32;
    communityFeature @46 :Bool;
    startingAccelRate @53 :Float32;
    steerMaxBP @11 :List(Float32);
    steerMaxV @12 :List(Float32);
    gasMaxBP @13 :List(Float32);
    gasMaxV @14 :List(Float32);
    brakeMaxBP @15 :List(Float32);
    brakeMaxV @16 :List(Float32);
    directAccelControl @30 :Bool;
    maxSteeringAngleDeg @54 :Float32;
    longitudinalActuatorDelayLowerBound @61 :Float32;
    stoppingControl @31 :Bool;
    radarTimeStep @45 :Float32 = 0.05;
    enableDsu @5 :Bool;
    enableBsm @56 :Bool;
    vEgoStarting @59 :Float32;
    startAccel @32 :Float32;
    startingState @70 :Bool;
    vEgoStopping @29 :Float32;
    stoppingDecelRate @52 :Float32;
  }
}
"""

_SCHEMA_CACHE_LOCK = threading.Lock()
_SCHEMA_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


def _safe_float(value: Any, default: float = 0.0) -> float:
  try:
    f = float(value)
    return f if math.isfinite(f) else default
  except (TypeError, ValueError):
    return default


def _ensure_fallback_car_capnp_dir() -> Path:
  """Write and return a persistent process-safe shim dir holding `car.capnp`."""
  shim_dir = Path(tempfile.gettempdir()) / "maverick_capnp_shim"
  shim_dir.mkdir(parents=True, exist_ok=True)
  target = shim_dir / "car.capnp"
  if not target.is_file() or target.read_text(encoding="utf-8") != _FALLBACK_CAR_CAPNP_SCHEMA:
    target.write_text(_FALLBACK_CAR_CAPNP_SCHEMA, encoding="utf-8")
  return shim_dir


def _extract_event_which(event: Any) -> str:
  which_attr = getattr(event, "which", None)
  if callable(which_attr):
    return str(which_attr())
  if isinstance(which_attr, str):
    return which_attr
  return str(getattr(event, "type", ""))


class CapnpRlogDecoder:
  """Native `pycapnp` + `zstandard` decoder for comma four `rlog.zst` / `qlog.zst` logs.

  Loads `openpilot/cereal/log.capnp` & `custom.capnp` directly (using `opendbc`'s
  `car.capnp` when present or a built-in exact-ordinal fallback shim otherwise) and
  extracts per-frame `carState`, `carStateBP`, GPS/Kalman localization, `anticipateState`,
  and `radarState.leadOne` telemetry. Gracefully reports unavailable when `pycapnp` or
  `zstandard` is not installed.
  """

  def __init__(
    self,
    cereal_dir: str | Path | None = None,
    opendbc_car_dir: str | Path | None = None,
  ) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    self.cereal_dir = Path(cereal_dir) if cereal_dir is not None else (repo_root / "openpilot" / "cereal")
    self._explicit_car_dir = Path(opendbc_car_dir) if opendbc_car_dir is not None else None
    self._repo_root = repo_root
    self.last_stream_truncated: bool = False

  @classmethod
  def is_available(cls) -> bool:
    """Return True when both `pycapnp` (`capnp`) and `zstandard` are importable."""
    try:
      import capnp  # type: ignore[import-not-found]  # noqa: F401
      import zstandard  # type: ignore[import-not-found]  # noqa: F401
      return True
    except ImportError:
      return False

  def _resolve_car_import_dir(self) -> Path:
    if self._explicit_car_dir is not None and (self._explicit_car_dir / "car.capnp").is_file():
      return self._explicit_car_dir
    submod = self._repo_root / "opendbc_repo" / "opendbc" / "car"
    if (submod / "car.capnp").is_file():
      return submod
    try:
      import opendbc  # type: ignore[import-not-found]
      pkg_car = Path(opendbc.__file__).resolve().parent / "car"
      if (pkg_car / "car.capnp").is_file():
        return pkg_car
    except Exception:
      pass
    return _ensure_fallback_car_capnp_dir()

  def load_schemas(self) -> tuple[Any, Any]:
    """Load and cache `(log_capnp, custom_capnp)` schemas via `pycapnp`."""
    try:
      import capnp  # type: ignore[import-not-found]
    except ImportError as exc:
      raise RuntimeError("pycapnp (`capnp`) is not installed") from exc

    cereal_resolved = self.cereal_dir.resolve()
    car_dir_resolved = self._resolve_car_import_dir().resolve()
    cache_key = (str(cereal_resolved), str(car_dir_resolved))

    with _SCHEMA_CACHE_LOCK:
      cached = _SCHEMA_CACHE.get(cache_key)
      if cached is not None:
        return cached

      capnp.remove_import_hook()
      imports = [str(cereal_resolved), str(car_dir_resolved)]
      log_schema = capnp.load(str(cereal_resolved / "log.capnp"), imports=imports)
      custom_schema = capnp.load(str(cereal_resolved / "custom.capnp"), imports=imports)
      _SCHEMA_CACHE[cache_key] = (log_schema, custom_schema)
      return log_schema, custom_schema

  @staticmethod
  def _decompress_log_bytes_checked(log_path: Path) -> tuple[bytes, bool]:
    """Decompress `.zst`/`.bz2`/raw log bytes, recovering all valid leading frames on truncation."""
    suffix = log_path.suffix.lower()
    truncated = False
    if suffix == ".zst":
      try:
        import zstandard  # type: ignore[import-not-found]
      except ImportError as exc:
        raise RuntimeError("zstandard is required to decompress .zst logs") from exc
      dctx = zstandard.ZstdDecompressor()
      chunks: list[bytes] = []
      dobj = dctx.decompressobj()
      in_frame = False
      with log_path.open("rb") as fh:
        while True:
          comp_buf = fh.read(65536)
          if not comp_buf:
            break
          pending = comp_buf
          while pending:
            in_frame = True
            try:
              out = dobj.decompress(pending)
            except (zstandard.ZstdError, EOFError, OSError) as exc:
              truncated = True
              logger.warning(
                "Truncated zstd stream in %s (recovered %d bytes): %s",
                log_path.name,
                sum(len(c) for c in chunks),
                exc,
              )
              pending = b""
              break
            if out:
              chunks.append(out)
            if dobj.eof:
              pending = dobj.unused_data
              dobj = dctx.decompressobj()
              in_frame = False
            else:
              pending = b""
          if truncated:
            break
      if in_frame and not truncated:
        truncated = True
        logger.warning(
          "Truncated zstd frame EOF in %s (recovered %d bytes)",
          log_path.name,
          sum(len(c) for c in chunks),
        )
      return b"".join(chunks), truncated
    if suffix == ".bz2":
      chunks = []
      with bz2.open(log_path, "rb") as fh:
        while True:
          try:
            buf = fh.read(65536)
          except (EOFError, OSError) as exc:
            truncated = True
            logger.warning("Truncated bz2 stream in %s (recovered %d bytes): %s", log_path.name, sum(len(c) for c in chunks), exc)
            break
          if not buf:
            break
          chunks.append(buf)
      return b"".join(chunks), truncated
    return log_path.read_bytes(), False

  @staticmethod
  def _decompress_log_bytes(log_path: Path) -> bytes:
    raw, _ = CapnpRlogDecoder._decompress_log_bytes_checked(log_path)
    return raw

  def iter_events(self, log_path: str | Path) -> Iterator[Any]:
    """Decompress and yield Cap'n Proto `Event` messages, recovering gracefully on truncation."""
    path = Path(log_path)
    log_schema, _ = self.load_schemas()
    raw, zst_truncated = self._decompress_log_bytes_checked(path)
    self.last_stream_truncated = zst_truncated
    if not raw:
      return
    yielded = 0
    try:
      for ev in log_schema.Event.read_multiple_bytes(raw, traversal_limit_in_words=2**30):
        yielded += 1
        yield ev
    except Exception as exc:
      self.last_stream_truncated = True
      logger.warning(
        "Truncated Cap'n Proto stream in %s after %d valid events: %s",
        path.name,
        yielded,
        exc,
      )

  @staticmethod
  def decode_events_with_summary(
    events: Iterable[Any],
    *,
    max_records: int | None = None,
  ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Decode events into `(per_frame_records, segment_telemetry_summary)` with zero wasted 100 Hz churn."""
    latest: dict[str, Any] = {
      "v_ego_mps": 0.0,
      "a_ego_mps2": 0.0,
      "yaw_rate_rad_s": 0.0,
      "gas_pressed": False,
      "brake_pressed": False,
      "esp_active": False,
      "standstill": True,
      "left_blinker": False,
      "right_blinker": False,
      "wheel_speeds": {"fl": 0.0, "fr": 0.0, "rl": 0.0, "rr": 0.0},
      "wheel_slip_mps": 0.0,
      "cruise_enabled": False,
      "v_cruise_mps": 0.0,
      "hv_battery_available": False,
      "hv_soc_perc": -1.0,
      "hv_soc_max_perc": 78.0,
      "hv_volt_actual": -1.0,
      "hv_volt_high_limit": -1.0,
      "hv_amps_actual": 0.0,
      "hv_power_flow_mode": "",
      "lat": 0.0,
      "lon": 0.0,
      "bearing_deg": 0.0,
      "gps_valid": False,
      "lead_present": False,
      "lead_d_rel_m": -1.0,
      "lead_v_lead_mps": 0.0,
      "anticipate_state": None,
      "cpu_temp_c": 58.0,
      "modeld_dropped_frames": 0,
      "modeld_frame_drop_perc": 0.0,
      "modeld_exec_ms": 18.0,
      "modeld_frame_age": 0,
    }

    seg_summary: dict[str, Any] = {
      "git_commit": "",
      "anticipate_frames": 0,
      "selfdrived_lag_count": 0,
      "modeld_lag_count": 0,
      "controls_mismatch_count": 0,
      "process_not_running_count": 0,
      "watchdog_disabled_count": 0,
      "safety_trip_count": 0,
      "max_cpu_temp_c": 0.0,
      "max_modeld_exec_ms": 0.0,
      "max_modeld_frame_age": 0,
      "truncated": False,
    }

    camera_records: list[dict[str, Any]] = []
    model_records: list[dict[str, Any]] = []
    car_records: list[dict[str, Any]] = []
    car_event_count = 0
    base_ns: int | None = None

    def _snapshot(ts_s: float) -> dict[str, Any]:
      rec = dict(latest)
      rec["wheel_speeds"] = dict(latest["wheel_speeds"])
      if isinstance(latest["anticipate_state"], dict):
        rec["anticipate_state"] = dict(latest["anticipate_state"])
      rec["timestamp_s"] = round(ts_s, 6)
      return rec

    for ev in events:
      which = _extract_event_which(ev)
      mono_ns = int(getattr(ev, "logMonoTime", 0) or 0)
      if base_ns is None and mono_ns > 0:
        base_ns = mono_ns
      ts_s = ((mono_ns - base_ns) * 1e-9) if (base_ns is not None and mono_ns > 0) else (car_event_count * 0.05)

      if which == "initData":
        init_d = getattr(ev, "initData", None)
        if init_d is not None:
          commit = str(getattr(init_d, "gitCommit", "") or "").strip()
          if commit:
            seg_summary["git_commit"] = commit

      elif which == "onroadEvents":
        ev_list = getattr(ev, "onroadEvents", None) or ()
        try:
          for oe in ev_list:
            ename = str(getattr(oe, "name", "") or "").strip()
            elower = ename.lower()
            if "selfdrivedlagging" in elower:
              seg_summary["selfdrived_lag_count"] += 1
            elif "modeldlagging" in elower:
              seg_summary["modeld_lag_count"] += 1
            elif "controlsmismatch" in elower:
              seg_summary["controls_mismatch_count"] += 1
            elif "processnotrunning" in elower:
              seg_summary["process_not_running_count"] += 1
        except Exception:
          pass

      elif which == "carState":
        car_event_count += 1
        cs = ev.carState
        v_ego = _safe_float(getattr(cs, "vEgo", 0.0), 0.0)
        latest["v_ego_mps"] = v_ego
        latest["a_ego_mps2"] = _safe_float(getattr(cs, "aEgo", 0.0), 0.0)
        latest["yaw_rate_rad_s"] = _safe_float(getattr(cs, "yawRate", 0.0), 0.0)
        latest["gas_pressed"] = bool(getattr(cs, "gasPressed", False))
        latest["brake_pressed"] = bool(getattr(cs, "brakePressed", False))
        latest["esp_active"] = bool(getattr(cs, "espActive", False))
        latest["standstill"] = bool(getattr(cs, "standstill", v_ego < 0.1))
        latest["left_blinker"] = bool(getattr(cs, "leftBlinker", False))
        latest["right_blinker"] = bool(getattr(cs, "rightBlinker", False))

        ws = getattr(cs, "wheelSpeeds", None)
        if ws is not None:
          fl = _safe_float(getattr(ws, "fl", 0.0), 0.0)
          fr = _safe_float(getattr(ws, "fr", 0.0), 0.0)
          rl = _safe_float(getattr(ws, "rl", 0.0), 0.0)
          rr = _safe_float(getattr(ws, "rr", 0.0), 0.0)
          latest["wheel_speeds"] = {"fl": fl, "fr": fr, "rl": rl, "rr": rr}
          latest["wheel_slip_mps"] = round(abs(((fl + fr) * 0.5) - ((rl + rr) * 0.5)), 4)

        cruise = getattr(cs, "cruiseState", None)
        if cruise is not None:
          latest["cruise_enabled"] = bool(getattr(cruise, "enabled", False))
          c_speed = _safe_float(getattr(cruise, "speed", 0.0), 0.0)
          if c_speed > 0.0:
            latest["v_cruise_mps"] = c_speed
        v_cruise_kph = _safe_float(getattr(cs, "vCruise", 0.0), 0.0)
        if latest["v_cruise_mps"] <= 0.0 and 0.0 < v_cruise_kph < 250.0:
          latest["v_cruise_mps"] = v_cruise_kph / 3.6

        # Skip allocating 100 Hz carState fallback snapshots once 20 Hz model/camera records exist
        if not model_records and not camera_records and (max_records is None or len(car_records) < max_records):
          car_records.append(_snapshot(ts_s))

      elif which == "carStateBP":
        bp = ev.carStateBP
        hb = getattr(bp, "hybridBattery", None)
        if hb is not None:
          avail = bool(getattr(hb, "dataAvailable", False))
          soc = _safe_float(getattr(hb, "socActual", -1.0), -1.0)
          latest["hv_battery_available"] = avail
          if avail or soc > 0.0:
            latest["hv_soc_perc"] = soc
          soc_max = _safe_float(getattr(hb, "socMaxPerc", 0.0), 0.0)
          if soc_max > 0.0:
            latest["hv_soc_max_perc"] = soc_max
          volt = _safe_float(getattr(hb, "voltActual", -1.0), -1.0)
          if volt > 0.0:
            latest["hv_volt_actual"] = volt
          vhi = _safe_float(getattr(hb, "voltHighLimit", -1.0), -1.0)
          if vhi > 0.0:
            latest["hv_volt_high_limit"] = vhi
          latest["hv_amps_actual"] = _safe_float(getattr(hb, "ampsActual", 0.0), 0.0)

        hd = getattr(bp, "hybridDrive", None)
        if hd is not None:
          pfm = getattr(hd, "powerFlowMode", "")
          if pfm:
            latest["hv_power_flow_mode"] = str(pfm)

      elif which in ("liveLocationKalman", "liveLocationKalmanDEPRECATED"):
        llk = getattr(ev, which)
        pos_geo = getattr(llk, "positionGeodetic", None)
        pos_vals = getattr(pos_geo, "value", None) if pos_geo is not None else None
        if pos_vals and len(pos_vals) >= 2:
          lat = _safe_float(pos_vals[0], 0.0)
          lon = _safe_float(pos_vals[1], 0.0)
          if abs(lat) > 1e-5 or abs(lon) > 1e-5:
            latest["lat"] = lat
            latest["lon"] = lon
            latest["gps_valid"] = bool(getattr(pos_geo, "valid", True))
        orient_ned = getattr(llk, "calibratedOrientationNED", None)
        ned_vals = getattr(orient_ned, "value", None) if orient_ned is not None else None
        if ned_vals and len(ned_vals) >= 3:
          latest["bearing_deg"] = math.degrees(_safe_float(ned_vals[2], 0.0)) % 360.0

      elif which in ("gpsLocationExternal", "gpsLocationSP", "gpsLocation"):
        gps = getattr(ev, which)
        lat = _safe_float(getattr(gps, "latitude", 0.0), 0.0)
        lon = _safe_float(getattr(gps, "longitude", 0.0), 0.0)
        has_fix = bool(getattr(gps, "hasFix", getattr(gps, "gpsOK", True)))
        if has_fix and (abs(lat) > 1e-5 or abs(lon) > 1e-5):
          latest["lat"] = lat
          latest["lon"] = lon
          latest["bearing_deg"] = _safe_float(getattr(gps, "bearingDeg", latest["bearing_deg"]), 0.0) % 360.0
          latest["gps_valid"] = True

      elif which == "radarState":
        lead = getattr(ev.radarState, "leadOne", None)
        if lead is not None:
          # Cap'n Proto `RadarState.LeadData` uses `present` (`Custom.LeadData` uses `status`)
          present = bool(getattr(lead, "present", getattr(lead, "status", False)))
          latest["lead_present"] = present
          latest["lead_d_rel_m"] = _safe_float(getattr(lead, "dRel", -1.0), -1.0) if present else -1.0
          latest["lead_v_lead_mps"] = _safe_float(getattr(lead, "vLead", 0.0), 0.0) if present else 0.0

      elif which == "anticipateState":
        ast = ev.anticipateState
        seg_summary["anticipate_frames"] += 1
        wd_raw = str(getattr(ast, "watchdogMode", "") or "").strip().lower()
        if wd_raw in ("disabled", "2"):
          seg_summary["watchdog_disabled_count"] += 1
        reason_str = str(getattr(ast, "reason", "") or "")
        if "safety_invariant_trip" in reason_str:
          seg_summary["safety_trip_count"] += 1
        latest["anticipate_state"] = {
          "valid": bool(getattr(ast, "valid", False)),
          "enabled": bool(getattr(ast, "enabled", False)),
          "shadow_mode": bool(getattr(ast, "shadowMode", True)),
          "actuate": bool(getattr(ast, "actuate", False)),
          "state": str(getattr(ast, "state", "clear")),
          "stop_kind": str(getattr(ast, "stopKind", "none")),
          "light_state": str(getattr(ast, "lightState", "unknown")),
          "map_dist_m": _safe_float(getattr(ast, "mapDistM", -1.0), -1.0),
          "vision_dist_m": _safe_float(getattr(ast, "visionDistM", -1.0), -1.0),
          "fused_dist_m": _safe_float(getattr(ast, "fusedDistM", -1.0), -1.0),
          "a_target_mps2": _safe_float(getattr(ast, "aTargetMps2", 0.0), 0.0),
          "watchdog_mode": wd_raw,
          "reason": reason_str,
          "weather_tier": int(getattr(ast, "weatherTier", 0) or 0),
          "weather_shadow_latched": bool(getattr(ast, "weatherShadowLatched", False)),
          "regen_headroom": _safe_float(getattr(ast, "regenHeadroom", 1.0), 1.0),
          "hv_soc_perc": _safe_float(getattr(ast, "hvSocPerc", -1.0), -1.0),
          "speed_limit_mph": int(getattr(ast, "speedLimitMph", 0) or 0),
          "green_light_ready": bool(getattr(ast, "greenLightReady", False)),
          "queue_looming_active": bool(getattr(ast, "queueLoomingActive", False)),
        }

      elif which == "deviceState":
        temps = getattr(ev.deviceState, "cpuTempC", None)
        if temps:
          finite = [_safe_float(t, math.nan) for t in temps]
          finite = [t for t in finite if math.isfinite(t)]
          if finite:
            max_t = max(finite)
            latest["cpu_temp_c"] = max_t
            if max_t > seg_summary["max_cpu_temp_c"]:
              seg_summary["max_cpu_temp_c"] = round(max_t, 2)

      elif which == "modelV2":
        mv2 = ev.modelV2
        latest["modeld_frame_drop_perc"] = _safe_float(getattr(mv2, "frameDropPerc", 0.0), 0.0)
        exec_s = _safe_float(getattr(mv2, "modelExecutionTime", 0.0), 0.0)
        if exec_s > 0.0:
          exec_ms = exec_s * 1000.0 if exec_s < 2.0 else exec_s
          latest["modeld_exec_ms"] = exec_ms
          if exec_ms > seg_summary["max_modeld_exec_ms"]:
            seg_summary["max_modeld_exec_ms"] = round(exec_ms, 2)
        frame_age = int(getattr(mv2, "frameAge", 0) or 0)
        latest["modeld_frame_age"] = frame_age
        if frame_age > seg_summary["max_modeld_frame_age"]:
          seg_summary["max_modeld_frame_age"] = frame_age
        latest["modeld_dropped_frames"] = int(getattr(mv2, "frameDrops", 0) or 0)
        if car_records:
          car_records.clear()
        if max_records is None or len(model_records) < max_records:
          model_records.append(_snapshot(ts_s))

      elif which in ("narrowRoadEncodeIdx", "narrowRoadCameraState"):
        if car_records:
          car_records.clear()
        if max_records is None or len(camera_records) < max_records:
          camera_records.append(_snapshot(ts_s))

      if max_records is not None and len(camera_records) >= max_records and len(model_records) >= max_records:
        break

    if model_records:
      chosen = model_records
    elif camera_records:
      chosen = camera_records
    else:
      chosen = car_records
    return (chosen[:max_records] if max_records is not None else chosen), seg_summary

  @staticmethod
  def decode_events(
    events: Iterable[Any],
    *,
    max_records: int | None = None,
  ) -> list[dict[str, Any]]:
    """Convert an event stream (Cap'n Proto `Event`s or test doubles) into per-frame telemetry dicts."""
    records, _ = CapnpRlogDecoder.decode_events_with_summary(events, max_records=max_records)
    return records

  def decode_telemetry_with_summary(
    self,
    log_path: str | Path,
    *,
    max_records: int | None = None,
  ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Decode an `rlog.zst`/`qlog.zst` file into `(per_frame_records, segment_telemetry_summary)`."""
    records, summary = self.decode_events_with_summary(self.iter_events(log_path), max_records=max_records)
    summary["truncated"] = bool(self.last_stream_truncated)
    return records, summary

  def decode_telemetry_records(
    self,
    log_path: str | Path,
    *,
    max_records: int | None = None,
  ) -> list[dict[str, Any]]:
    """Decode an `rlog.zst`/`qlog.zst` file into per-frame synchronized telemetry dicts."""
    records, _ = self.decode_telemetry_with_summary(log_path, max_records=max_records)
    return records


def _build_ego_state_from_record(rec: dict[str, Any], ts_s: float) -> EgoState:
  """Build an `EgoState` populating all core + v2 fields supported by `types.EgoState`."""
  v_ego = _safe_float(rec.get("v_ego_mps", 0.0), 0.0)
  lat = _safe_float(rec.get("lat", 0.0), 0.0)
  lon = _safe_float(rec.get("lon", 0.0), 0.0)
  gps_valid = bool(rec.get("gps_valid", abs(lat) > 1e-5 or abs(lon) > 1e-5))
  candidate_kwargs: dict[str, Any] = {
    "v_ego_mps": v_ego,
    "a_ego_mps2": _safe_float(rec.get("a_ego_mps2", 0.0), 0.0),
    "lat": lat,
    "lon": lon,
    "bearing_deg": _safe_float(rec.get("bearing_deg", 0.0), 0.0),
    "yaw_rate_rad_s": _safe_float(rec.get("yaw_rate_rad_s", 0.0), 0.0),
    "gas_pressed": bool(rec.get("gas_pressed", False)),
    "brake_pressed": bool(rec.get("brake_pressed", False)),
    "standstill": bool(rec.get("standstill", v_ego < 0.1)),
    "cruise_enabled": bool(rec.get("cruise_enabled", True)),
    "v_cruise_mps": _safe_float(rec.get("v_cruise_mps", v_ego), v_ego),
    "gps_valid": gps_valid,
    "timestamp_s": ts_s,
    "left_blinker": bool(rec.get("left_blinker", False)),
    "right_blinker": bool(rec.get("right_blinker", False)),
    "esp_active": bool(rec.get("esp_active", False)),
    "wheel_slip_mps": _safe_float(rec.get("wheel_slip_mps", 0.0), 0.0),
    "hv_soc_perc": _safe_float(rec.get("hv_soc_perc", -1.0), -1.0),
    "hv_soc_max_perc": _safe_float(rec.get("hv_soc_max_perc", 78.0), 78.0),
    "hv_volt_actual": _safe_float(rec.get("hv_volt_actual", -1.0), -1.0),
    "hv_volt_high_limit": _safe_float(rec.get("hv_volt_high_limit", -1.0), -1.0),
    "hv_amps_actual": _safe_float(rec.get("hv_amps_actual", 0.0), 0.0),
    "hv_power_flow_mode": str(rec.get("hv_power_flow_mode", "")),
    "lead_present": bool(rec.get("lead_present", False)),
    "lead_d_rel_m": _safe_float(rec.get("lead_d_rel_m", -1.0), -1.0),
    "lead_v_lead_mps": _safe_float(rec.get("lead_v_lead_mps", 0.0), 0.0),
  }
  valid_fields = set(EgoState.__dataclass_fields__.keys())
  return EgoState(**{k: v for k, v in candidate_kwargs.items() if k in valid_fields})


@dataclass(slots=True)
class MinerConfig:
  """Thresholds and storage lifecycle controls for CPU-only hard-case mining."""

  osm_miss_watch_dist_m: float = 120.0
  osm_miss_trigger_dist_m: float = 70.0
  osm_miss_min_dist_m: float = 5.0
  unmapped_min_hits: int = 3
  unmapped_min_conf: float = 0.50
  borderline_conf_min: float = 0.20
  borderline_conf_max: float = 0.45
  far_signal_min_conf: float = 0.25
  far_signal_osm_radius_m: float = 220.0
  regen_ceiling_soc_perc: float = 72.0
  regen_ceiling_high_decel_mps2: float = -1.6
  regen_ceiling_min_speed_mps: float = 2.0
  weather_slip_threshold_mps: float = 1.2
  weather_slip_min_speed_mps: float = 3.0
  low_light_luma_threshold: float = 55.0
  clip_cooldown_s: float = 4.0
  max_clips_per_segment: int = 40
  prune_inbox: bool = True
  stage1_conf_threshold: float = 0.20
  stage1_phase: int = 3
  max_frames: int | None = None
  fps_fallback: float = 20.0


@dataclass(slots=True)
class MinedClipResult:
  """One extracted hard-case keyframe clip written to disk and `mined_clips`."""

  clip_id: str
  segment_id: str
  frame_idx: int
  timestamp_s: float
  reason: str
  image_path: str
  meta_path: str
  clip_meta: dict[str, Any] = field(default_factory=dict)

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)


@dataclass(slots=True)
class SegmentMineSummary:
  """End-to-end outcome for mining and archiving/pruning one route segment."""

  segment_id: str
  route_id: str
  frames_processed: int
  miles: float
  hard_case_count: int
  reason_counts: dict[str, int]
  clips: list[MinedClipResult]
  status: str
  archived_path: str | None
  pruned: bool

  def to_dict(self) -> dict[str, Any]:
    return {
      "segment_id": self.segment_id,
      "route_id": self.route_id,
      "frames_processed": self.frames_processed,
      "miles": round(self.miles, 4),
      "hard_case_count": self.hard_case_count,
      "reason_counts": dict(self.reason_counts),
      "clips": [c.to_dict() for c in self.clips],
      "status": self.status,
      "archived_path": self.archived_path,
      "pruned": self.pruned,
    }


def _write_minimal_png(rgb_u8: np.ndarray, dst: Path) -> None:
  """Pure-stdlib 24-bit RGB PNG writer (zero PIL/cv2 dependency fallback)."""
  h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
  raw_rows = bytearray()
  contig = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
  for row in range(h):
    raw_rows.append(0)  # PNG filter type 0 (None)
    raw_rows.extend(contig[row].tobytes())

  def _chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

  ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
  idat = zlib.compress(bytes(raw_rows), level=6)
  png_bytes = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
  dst.write_bytes(png_bytes)


def save_rgb_png(rgb_frame: np.ndarray, dst_path: str | Path) -> Path:
  """Save an HxWx3 RGB uint8 frame to PNG atomically using PIL, cv2, or stdlib PNG."""
  dst = Path(dst_path)
  dst.parent.mkdir(parents=True, exist_ok=True)
  arr = np.asarray(rgb_frame, dtype=np.uint8)
  if arr.ndim == 2:
    arr = np.stack([arr, arr, arr], axis=-1)
  elif arr.ndim == 3 and arr.shape[2] > 3:
    arr = arr[:, :, :3]

  tmp = dst.with_suffix(".tmp.png")
  try:
    try:
      from PIL import Image  # type: ignore[import-not-found]
      Image.fromarray(arr).save(str(tmp), format="PNG")
    except ImportError:
      try:
        import cv2  # type: ignore[import-not-found]
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(tmp), bgr):
          _write_minimal_png(arr, tmp)
      except ImportError:
        _write_minimal_png(arr, tmp)
    tmp.replace(dst)
  finally:
    if tmp.exists():
      tmp.unlink()
  return dst


def resolve_stage1_model_path(
  db: FlywheelDB,
  cfg: FlywheelConfig,
  override: str | Path | None = None,
) -> Path | None:
  """Locate the active Stage-1 ONNX weights (override -> DB active -> hot models -> repo)."""
  candidates: list[Path] = []
  if override is not None:
    candidates.append(Path(override))
  active = db.get_active_model_version()
  if active and active.get("onnx_path"):
    candidates.append(Path(str(active["onnx_path"])))
  candidates.append(cfg.models_dir / cfg.device_model_filename)
  candidates.append(cfg.repo_root / "models" / cfg.device_model_filename)
  for cand in candidates:
    if cand.is_file() and cand.stat().st_size > 0:
      return cand
  return None


def resolve_osm_index_path(
  db: FlywheelDB,
  cfg: FlywheelConfig,
  override: str | Path | None = None,
) -> Path | None:
  """Locate the offline Washington OSM SQLite R-Tree database."""
  candidates: list[Path] = []
  if override is not None:
    candidates.append(Path(override))
  latest_osm = db.get_latest_osm_run()
  if latest_osm and latest_osm.get("db_path"):
    candidates.append(Path(str(latest_osm["db_path"])))
  candidates.extend(
    [
      cfg.osm_dir / "wa_maverick_stops.sqlite",
      cfg.osm_dir / cfg.device_osm_filename,
      cfg.repo_root / "data" / "wa_maverick_stops.sqlite",
      cfg.repo_root / "data" / cfg.device_osm_filename,
    ]
  )
  for cand in candidates:
    if cand.is_file() and cand.stat().st_size > 0:
      return cand
  return None


def _compute_mean_luma(rgb_frame: np.ndarray) -> float:
  if rgb_frame.size == 0:
    return 0.0
  # Subsample stride 8 for fast CPU-only brightness estimation
  sub = rgb_frame[::8, ::8]
  if sub.ndim == 3 and sub.shape[2] >= 3:
    luma = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
    return float(np.mean(luma))
  return float(np.mean(sub))


def _is_within_dir(child: Path, parent: Path) -> bool:
  try:
    child.resolve().relative_to(parent.resolve())
    return True
  except ValueError:
    return False


def _copy_segment_to_cold_archive(segment_dir: Path, cold_dest: Path) -> Path:
  """Copy raw segment files into cold archive directory with size verification."""
  cold_dest.mkdir(parents=True, exist_ok=True)
  if segment_dir.resolve() == cold_dest.resolve():
    return cold_dest

  for item in sorted(segment_dir.iterdir()):
    if not item.is_file():
      continue
    dst_file = cold_dest / item.name
    if dst_file.exists() and dst_file.stat().st_size == item.stat().st_size:
      continue
    tmp_file = cold_dest / f"{item.name}.part"
    shutil.copy2(item, tmp_file)
    if tmp_file.stat().st_size != item.stat().st_size:
      tmp_file.unlink(missing_ok=True)
      raise OSError(f"Size mismatch archiving {item} -> {dst_file}")
    tmp_file.replace(dst_file)
  return cold_dest


def flush_pending_archives(db: FlywheelDB, cfg: FlywheelConfig) -> dict[str, Any]:
  """Move segments staged in hot `routes_pending_archive/` to cold archive once online."""
  pending_root = cfg.pending_archive_dir
  if not pending_root.is_dir():
    return {"moved": [], "failed": []}
  moved: list[str] = []
  failed: list[dict[str, str]] = []
  for seg_dir in sorted(p for p in pending_root.iterdir() if p.is_dir()):
    seg_id = seg_dir.name
    cold_dest = cfg.cold_routes_root / seg_id
    try:
      _copy_segment_to_cold_archive(seg_dir, cold_dest)
      shutil.rmtree(seg_dir, ignore_errors=True)
      db.update_segment(seg_id, status="archived", archived_path=str(cold_dest))
      moved.append(seg_id)
    except OSError as exc:
      failed.append({"segment_id": seg_id, "error": str(exc)})
  return {"moved": moved, "failed": failed}


def _derive_route_id(segment_id: str) -> str:
  parts = segment_id.rsplit("--", 1)
  if len(parts) == 2 and parts[1].isdigit():
    return parts[0]
  return segment_id


class HardCaseMiner:
  """CPU-only segment hard-case miner, keyframe extractor, and archive/prune manager."""

  def __init__(
    self,
    db: FlywheelDB,
    cfg: FlywheelConfig,
    *,
    miner_cfg: MinerConfig | None = None,
    stage1_model_path: str | Path | None = None,
    osm_index_path: str | Path | None = None,
    pipeline: SignVisionPipeline | None = None,
    osm_index: OsmSpatialIndex | None = None,
    frame_loader_fn: Callable[[Path], Iterable[ReplayFrame]] | None = None,
    rlog_decoder: CapnpRlogDecoder | None = None,
    archive_copy_fn: Callable[[Path, Path], Path] = _copy_segment_to_cold_archive,
    save_png_fn: Callable[[np.ndarray, Path], Path] = save_rgb_png,
  ) -> None:
    self.db = db
    self.cfg = cfg
    self.miner_cfg = miner_cfg or MinerConfig()
    self._stage1_model_override = stage1_model_path
    self._osm_path_override = osm_index_path
    self._injected_pipeline = pipeline
    self._injected_osm = osm_index
    self._frame_loader_fn = frame_loader_fn
    self._rlog_decoder = rlog_decoder
    self._archive_copy_fn = archive_copy_fn
    self._save_png_fn = save_png_fn
    self._last_log_summary: dict[str, Any] = {}

  def _build_pipeline(self) -> SignVisionPipeline:
    if self._injected_pipeline is not None:
      return self._injected_pipeline
    model_path = resolve_stage1_model_path(self.db, self.cfg, self._stage1_model_override)
    s1_cfg = Stage1Config(
      model_path=model_path,
      input_hw=COMMA4_STAGE1_INPUT_HW,
      phase=self.miner_cfg.stage1_phase,
      conf_threshold=self.miner_cfg.stage1_conf_threshold,
      preferred_backend="auto",
    )
    return SignVisionPipeline(
      stage1=Stage1Detector(config=s1_cfg),
      stage2=Stage2CropClassifier(enable_hsv_sanity_check=True),
      apply_isolation=False,
    )

  def _open_osm_index(self) -> tuple[OsmSpatialIndex | None, bool]:
    if self._injected_osm is not None:
      return self._injected_osm, False
    osm_path = resolve_osm_index_path(self.db, self.cfg, self._osm_path_override)
    if osm_path is None:
      return None, False
    idx = OsmSpatialIndex(osm_path, read_only=True)
    if not idx.is_available:
      idx.close()
      return None, False
    return idx, True

  def _iter_segment_frames(self, segment_dir: Path, osm_path: Path | None) -> Iterable[ReplayFrame]:
    if self._frame_loader_fn is not None:
      return self._frame_loader_fn(segment_dir)

    loader = RealRouteLoader(segment_dir, osm_index_path=osm_path)
    files = loader.discover_files()
    log_path = files.get("log")
    jsonl_path = files.get("jsonl")

    # Prefer native pycapnp rlog.zst decoding whenever a raw log exists and pycapnp is available;
    # gracefully fall back to RealRouteLoader (telemetry.jsonl / openpilot LogReader) otherwise.
    if log_path is not None and jsonl_path is None:
      decoder = self._rlog_decoder if self._rlog_decoder is not None else CapnpRlogDecoder()
      if self._rlog_decoder is not None or CapnpRlogDecoder.is_available():
        try:
          if hasattr(decoder, "decode_telemetry_with_summary"):
            records, log_summary = decoder.decode_telemetry_with_summary(log_path, max_records=self.miner_cfg.max_frames)
            self._last_log_summary = dict(log_summary)
          else:
            records = decoder.decode_telemetry_records(log_path, max_records=self.miner_cfg.max_frames)
          if records:
            return self._iter_frames_from_records(loader, files.get("video"), records)
        except Exception as exc:
          logger.warning("CapnpRlogDecoder fallback to RealRouteLoader for %s: %s", log_path.name, exc)

    return loader.iter_frames(max_frames=self.miner_cfg.max_frames, fps=self.miner_cfg.fps_fallback)

  def _iter_frames_from_records(
    self,
    loader: RealRouteLoader,
    video_path: Path | None,
    records: list[dict[str, Any]],
  ) -> Iterator[ReplayFrame]:
    max_frames = self.miner_cfg.max_frames
    fps = max(self.miner_cfg.fps_fallback, 1.0)
    if video_path is not None and video_path.is_file():
      try:
        frame_iter: Iterator[np.ndarray] = loader._iter_video_frames(video_path, max_frames=max_frames)
      except Exception:
        limit = min(len(records), max_frames) if max_frames is not None else len(records)
        frame_iter = (np.zeros((DEFAULT_FRAME_HEIGHT, DEFAULT_FRAME_WIDTH, 3), dtype=np.uint8) for _ in range(limit))
    else:
      limit = min(len(records), max_frames) if max_frames is not None else len(records)
      frame_iter = (np.zeros((DEFAULT_FRAME_HEIGHT, DEFAULT_FRAME_WIDTH, 3), dtype=np.uint8) for _ in range(limit))

    for idx, rgb in enumerate(frame_iter):
      rec = records[min(idx, len(records) - 1)]
      ts_s = _safe_float(rec.get("timestamp_s", idx / fps), idx / fps)
      ego = _build_ego_state_from_record(rec, ts_s)
      health = HealthSnapshot(
        cpu_temp_c=_safe_float(rec.get("cpu_temp_c", 58.0), 58.0),
        modeld_dropped_frames=int(rec.get("modeld_dropped_frames", 0) or 0),
        modeld_frame_drop_perc=_safe_float(rec.get("modeld_frame_drop_perc", 0.0), 0.0),
        modeld_exec_ms=_safe_float(rec.get("modeld_exec_ms", 18.0), 18.0),
        modeld_frame_age=int(rec.get("modeld_frame_age", 0) or 0),
        timestamp_s=ts_s,
      )
      yield ReplayFrame(
        frame_idx=idx,
        timestamp_s=ts_s,
        rgb_frame=rgb,
        ego=ego,
        map_anchors=[],
        health=health,
      )

  def mine_segment(
    self,
    segment_dir: str | Path,
    *,
    segment_id: str | None = None,
    route_id: str | None = None,
    voltage_mv: int | None = None,
  ) -> SegmentMineSummary:
    """Mine one synced segment for hard cases, save PNGs, archive or prune raw files."""
    seg_path = Path(segment_dir)
    seg_id = segment_id or seg_path.name
    r_id = route_id or _derive_route_id(seg_id)
    ensure_directories(self.cfg, include_cold=False)

    mcfg = self.miner_cfg
    pipeline = self._build_pipeline()
    planner = AnticipatePlanner(HybridRegenConfig.from_profile(RegenProfile.EARLY_GLIDE_HYBRID))

    osm_index, owns_osm = self._open_osm_index()
    tracker = MapAnchorTracker(osm_index, query_radius_m=mcfg.far_signal_osm_radius_m) if osm_index is not None else None
    osm_available = osm_index is not None and osm_index.is_available
    osm_path_for_loader = None if self._injected_osm is not None else resolve_osm_index_path(
      self.db, self.cfg, self._osm_path_override
    )

    clips: list[MinedClipResult] = []
    reason_counts: dict[str, int] = {}
    frames_processed = 0
    traveled_m = 0.0
    prev_ts: float | None = None
    self._last_log_summary = {}
    replay_wd_disabled_count = 0
    replay_safety_trip_count = 0

    def _wd_mode_label(mode: Any) -> str:
      if mode == WatchdogMode.DISABLED or str(mode).upper().endswith("DISABLED"):
        return "DISABLED"
      if mode == WatchdogMode.THROTTLED_4HZ or "THROTTLED" in str(mode).upper():
        return "DEGRADED"
      return "FULL"

    # Stateful trackers for deduplication & transition detection
    prev_planner_state: AnticipateStateCode = AnticipateStateCode.CLEAR
    prev_light_states: dict[int, TrafficLightState] = {}
    watched_osm_nodes: dict[int, dict[str, Any]] = {}
    last_emitted_ts: dict[tuple[str, int], float] = {}

    def _can_emit(reason: str, key_id: int, ts_s: float) -> bool:
      if len(clips) >= mcfg.max_clips_per_segment:
        return False
      prev_emit = last_emitted_ts.get((reason, key_id))
      if prev_emit is not None and (ts_s - prev_emit) < mcfg.clip_cooldown_s:
        return False
      return True

    def _record_clip(
      rf: ReplayFrame,
      reason: str,
      key_id: int,
      detections: Sequence[VisionDetection],
      anchor: MapAnchor | None,
      decision: AnticipateDecision,
      extra_meta: dict[str, Any] | None = None,
    ) -> None:
      if not _can_emit(reason, key_id, rf.timestamp_s):
        return
      last_emitted_ts[(reason, key_id)] = rf.timestamp_s
      clip_id = f"{seg_id}__f{rf.frame_idx:05d}__{reason}"
      out_dir = self.cfg.mined_dir / seg_id
      img_path = out_dir / f"{clip_id}.png"
      meta_path = out_dir / f"{clip_id}.json"

      self._save_png_fn(rf.rgb_frame, img_path)
      mean_luma = round(_compute_mean_luma(rf.rgb_frame), 2)
      clip_meta: dict[str, Any] = {
        "clip_id": clip_id,
        "segment_id": seg_id,
        "route_id": r_id,
        "frame_idx": rf.frame_idx,
        "timestamp_s": round(rf.timestamp_s, 3),
        "reason": reason,
        "v_ego_mps": round(rf.ego.v_ego_mps, 3),
        "a_ego_mps2": round(rf.ego.a_ego_mps2, 3),
        "lat": rf.ego.lat,
        "lon": rf.ego.lon,
        "bearing_deg": round(rf.ego.bearing_deg, 2),
        "gas_pressed": bool(rf.ego.gas_pressed),
        "brake_pressed": bool(rf.ego.brake_pressed),
        "esp_active": bool(getattr(rf.ego, "esp_active", False)),
        "wheel_slip_mps": round(_safe_float(getattr(rf.ego, "wheel_slip_mps", 0.0), 0.0), 3),
        "left_blinker": bool(getattr(rf.ego, "left_blinker", False)),
        "hv_soc_perc": round(_safe_float(getattr(rf.ego, "hv_soc_perc", -1.0), -1.0), 2),
        "hv_amps_actual": round(_safe_float(getattr(rf.ego, "hv_amps_actual", 0.0), 0.0), 2),
        "hv_power_flow_mode": str(getattr(rf.ego, "hv_power_flow_mode", "")),
        "lead_present": bool(getattr(rf.ego, "lead_present", False)),
        "lead_d_rel_m": round(_safe_float(getattr(rf.ego, "lead_d_rel_m", -1.0), -1.0), 2),
        "lead_v_lead_mps": round(_safe_float(getattr(rf.ego, "lead_v_lead_mps", 0.0), 0.0), 2),
        "planner_state": decision.state.name,
        "watchdog_mode": _wd_mode_label(decision.watchdog_mode),
        "map_anchor": anchor.to_dict() if anchor is not None else None,
        "detections": [d.to_dict() for d in detections],
        "mean_luma": mean_luma,
        "is_low_light": mean_luma < mcfg.low_light_luma_threshold,
      }
      if extra_meta:
        clip_meta.update(extra_meta)

      meta_path.parent.mkdir(parents=True, exist_ok=True)
      meta_path.write_text(json.dumps(clip_meta, indent=2) + "\n", encoding="utf-8")

      self.db.add_mined_clip(
        clip_id=clip_id,
        segment_id=seg_id,
        frame_idx=rf.frame_idx,
        reason=reason,
        image_path=img_path,
        clip_meta=clip_meta,
      )
      reason_counts[reason] = reason_counts.get(reason, 0) + 1
      clips.append(
        MinedClipResult(
          clip_id=clip_id,
          segment_id=seg_id,
          frame_idx=rf.frame_idx,
          timestamp_s=rf.timestamp_s,
          reason=reason,
          image_path=str(img_path),
          meta_path=str(meta_path),
          clip_meta=clip_meta,
        )
      )

    try:
      for rf in self._iter_segment_frames(seg_path, osm_path_for_loader):
        frames_processed += 1
        dt = max(0.01, min(1.0, rf.timestamp_s - prev_ts)) if prev_ts is not None else (1.0 / mcfg.fps_fallback)
        if prev_ts is not None:
          traveled_m += max(0.0, rf.ego.v_ego_mps) * dt
        prev_ts = rf.timestamp_s

        # Resolve OSM map anchors (prefer injected/pre-attached anchors, else live tracker query)
        anchors: list[MapAnchor] = list(rf.map_anchors)
        if not anchors and tracker is not None and rf.ego.gps_valid:
          anchors = tracker.query_candidates(rf.ego.lat, rf.ego.lon, rf.ego.bearing_deg, rf.ego.v_ego_mps)
        primary_anchor = anchors[0] if anchors else None
        has_osm_signal = any(a.kind == StopKind.TRAFFIC_SIGNAL for a in anchors)
        has_osm_stop = any(a.kind == StopKind.STOP_SIGN and 0.0 <= a.d_map_m <= 180.0 for a in anchors)

        detections, wd_status = pipeline.process_frame(
          rf.rgb_frame,
          v_ego=rf.ego.v_ego_mps,
          yaw_rate=rf.ego.yaw_rate_rad_s,
          timestamp=rf.timestamp_s,
          health=rf.health,
        )
        decision = planner.update(
          rf.ego,
          primary_anchor,
          detections,
          wd_status,
          enabled=True,
          shadow_mode=True,
          dt=dt,
        )

        # Track replay watchdog & safety invariant counts alongside raw rlog telemetry
        if wd_status.mode == WatchdogMode.DISABLED:
          replay_wd_disabled_count += 1

        # Trigger 0: runtime safety_invariant_trip anomaly (always highest priority)
        if "safety_invariant_trip" in str(decision.reason or ""):
          replay_safety_trip_count += 1
          _record_clip(
            rf,
            REASON_SAFETY_INVARIANT_TRIP,
            primary_anchor.node_id if primary_anchor is not None else 0,
            detections,
            primary_anchor,
            decision,
            {"safety_reason": str(decision.reason)},
          )

        # Trigger 1: gas_override during active pre-coast / braking / hold
        was_active_stop = prev_planner_state in (
          AnticipateStateCode.MAP_PRE_COAST,
          AnticipateStateCode.VISION_CONFIRMED_BRAKING,
          AnticipateStateCode.STOPPED_HOLD,
        )
        if (was_active_stop and rf.ego.gas_pressed) or (
          decision.state == AnticipateStateCode.DRIVER_RELEASED_LATCHOUT
          and prev_planner_state != AnticipateStateCode.DRIVER_RELEASED_LATCHOUT
        ):
          override_node = primary_anchor.node_id if primary_anchor is not None else 0
          _record_clip(
            rf,
            REASON_GAS_OVERRIDE,
            override_node,
            detections,
            primary_anchor,
            decision,
            {"prev_state": prev_planner_state.name},
          )

        # Trigger 2: osm_hit_vision_miss (OSM stop/signal <=120m unconfirmed by vision at <=70m)
        for anc in anchors:
          if anc.kind not in _ACTIONABLE_OSM_KINDS:
            continue
          if 0.0 <= anc.d_map_m <= mcfg.osm_miss_watch_dist_m:
            entry = watched_osm_nodes.setdefault(anc.node_id, {"seen_vision": False, "emitted": False, "kind": anc.kind})
            matched = any(
              d.resolved_stop_kind == anc.kind and d.confidence >= 0.35 and d.in_forward_cone
              for d in detections
            )
            if matched:
              entry["seen_vision"] = True
            elif (
              not entry["seen_vision"]
              and not entry["emitted"]
              and mcfg.osm_miss_min_dist_m <= anc.d_map_m <= mcfg.osm_miss_trigger_dist_m
            ):
              entry["emitted"] = True
              _record_clip(
                rf,
                REASON_OSM_HIT_VISION_MISS,
                anc.node_id,
                detections,
                anc,
                decision,
                {"missed_node_id": anc.node_id, "missed_kind": anc.kind.name, "d_map_m": round(anc.d_map_m, 2)},
              )

        # Trigger 3: unmapped_vision_hit (locked stop sign with no OSM match)
        if not has_osm_stop:
          for det in detections:
            if (
              det.resolved_stop_kind == StopKind.STOP_SIGN
              and det.in_forward_cone
              and det.hits >= mcfg.unmapped_min_hits
              and det.confidence >= mcfg.unmapped_min_conf
            ):
              _record_clip(
                rf,
                REASON_UNMAPPED_VISION_HIT,
                det.track_id,
                detections,
                primary_anchor,
                decision,
                {"track_id": det.track_id, "vision_conf": round(det.confidence, 3), "hits": det.hits},
              )
              break

        # Trigger 4: yellow_transition (light enters YELLOW or planner enters YELLOW_COMMIT)
        yellow_triggered = False
        if (
          decision.state == AnticipateStateCode.YELLOW_COMMIT
          and prev_planner_state != AnticipateStateCode.YELLOW_COMMIT
        ):
          yellow_triggered = True
          _record_clip(
            rf,
            REASON_YELLOW_TRANSITION,
            primary_anchor.node_id if primary_anchor is not None else 0,
            detections,
            primary_anchor,
            decision,
            {"trigger": "yellow_commit"},
          )

        for det in detections:
          if det.resolved_stop_kind != StopKind.TRAFFIC_SIGNAL:
            continue
          prev_light = prev_light_states.get(det.track_id, TrafficLightState.UNKNOWN)
          prev_light_states[det.track_id] = det.light_state
          if not yellow_triggered and det.light_state == TrafficLightState.YELLOW and prev_light != TrafficLightState.YELLOW:
            yellow_triggered = True
            _record_clip(
              rf,
              REASON_YELLOW_TRANSITION,
              det.track_id,
              detections,
              primary_anchor,
              decision,
              {"trigger": "light_to_yellow", "prev_light": prev_light.name, "track_id": det.track_id},
            )

        # Trigger 5: borderline_or_hard_negative (0.20-0.45 conf or traffic-light far from OSM signal)
        for det in detections:
          is_borderline = (
            det.resolved_stop_kind in (StopKind.STOP_SIGN, StopKind.TRAFFIC_SIGNAL) or det.cls == "speed_limit_sign"
          ) and (mcfg.borderline_conf_min <= det.confidence <= mcfg.borderline_conf_max)
          is_far_signal_fp = (
            osm_available
            and det.resolved_stop_kind == StopKind.TRAFFIC_SIGNAL
            and det.confidence >= mcfg.far_signal_min_conf
            and not has_osm_signal
          )
          if is_borderline or is_far_signal_fp:
            sub_reason = "far_from_osm_signal" if is_far_signal_fp else "borderline_confidence"
            _record_clip(
              rf,
              REASON_BORDERLINE_HARD_NEG,
              det.track_id,
              detections,
              primary_anchor,
              decision,
              {"sub_reason": sub_reason, "det_cls": det.cls, "det_conf": round(det.confidence, 3)},
            )
            break

        # Trigger 6: regen_ceiling_friction (HV SOC >= 72% while friction braking / high decel)
        hv_soc = _safe_float(getattr(rf.ego, "hv_soc_perc", -1.0), -1.0)
        high_decel = rf.ego.a_ego_mps2 <= mcfg.regen_ceiling_high_decel_mps2
        if (
          hv_soc >= mcfg.regen_ceiling_soc_perc
          and rf.ego.v_ego_mps >= mcfg.regen_ceiling_min_speed_mps
          and (rf.ego.brake_pressed or high_decel)
        ):
          regen_key = primary_anchor.node_id if primary_anchor is not None else 0
          _record_clip(
            rf,
            REASON_REGEN_CEILING_FRICTION,
            regen_key,
            detections,
            primary_anchor,
            decision,
            {
              "hv_soc_perc": round(hv_soc, 2),
              "hv_amps_actual": round(_safe_float(getattr(rf.ego, "hv_amps_actual", 0.0), 0.0), 2),
              "hv_power_flow_mode": str(getattr(rf.ego, "hv_power_flow_mode", "")),
              "trigger": "brake_pressed" if rf.ego.brake_pressed else "high_decel",
            },
          )

        # Trigger 7: weather_slip_event (espActive or FWD wheel slip during approach)
        esp_active = bool(getattr(rf.ego, "esp_active", False))
        wheel_slip = _safe_float(getattr(rf.ego, "wheel_slip_mps", 0.0), 0.0)
        in_approach = (
          primary_anchor is not None
          or bool(detections)
          or rf.ego.brake_pressed
          or rf.ego.a_ego_mps2 <= -0.5
          or decision.state in (AnticipateStateCode.MAP_PRE_COAST, AnticipateStateCode.VISION_CONFIRMED_BRAKING)
        )
        slip_triggered = (esp_active and rf.ego.v_ego_mps >= 1.0) or (
          wheel_slip >= mcfg.weather_slip_threshold_mps
          and rf.ego.v_ego_mps >= mcfg.weather_slip_min_speed_mps
          and in_approach
        )
        if slip_triggered:
          slip_key = primary_anchor.node_id if primary_anchor is not None else 0
          _record_clip(
            rf,
            REASON_WEATHER_SLIP_EVENT,
            slip_key,
            detections,
            primary_anchor,
            decision,
            {
              "esp_active": esp_active,
              "wheel_slip_mps": round(wheel_slip, 3),
              "in_approach": in_approach,
              "trigger": "esp_active" if esp_active else "wheel_slip",
            },
          )

        prev_planner_state = decision.state
    finally:
      if owns_osm and osm_index is not None:
        osm_index.close()

    miles = traveled_m / METERS_PER_MILE
    hard_case_count = len(clips)
    archived_path: str | None = None
    pruned = False
    status = "mined"

    if hard_case_count >= 1:
      cold_dest = self.cfg.cold_routes_root / seg_id
      archived_ok = False
      try:
        if seg_path.is_dir():
          self._archive_copy_fn(seg_path, cold_dest)
        else:
          cold_dest.mkdir(parents=True, exist_ok=True)
        archived_path = str(cold_dest)
        status = "archived"
        archived_ok = True
      except OSError as exc:
        # Cold archive (USB E:) momentarily offline -> keep safely in hot routes_pending_archive/
        logger.warning(
          "Cold archive %s unavailable for %s (%s); staging in hot %s",
          cold_dest,
          seg_id,
          exc,
          self.cfg.pending_archive_dir,
        )
        pending_dest = self.cfg.pending_archive_dir / seg_id
        if seg_path.is_dir():
          _copy_segment_to_cold_archive(seg_path, pending_dest)
        else:
          pending_dest.mkdir(parents=True, exist_ok=True)
        archived_path = str(pending_dest)
        status = "pending_archive"
        archived_ok = True

      # Remove temporary raw copy from hot SSD inbox after archive/staging verification
      if archived_ok and mcfg.prune_inbox and seg_path.is_dir() and _is_within_dir(seg_path, self.cfg.inbox_dir):
        shutil.rmtree(seg_path, ignore_errors=True)
    else:
      status = "pruned"
      pruned = True
      if mcfg.prune_inbox and seg_path.is_dir() and _is_within_dir(seg_path, self.cfg.inbox_dir):
        shutil.rmtree(seg_path, ignore_errors=True)

    log_sum = self._last_log_summary
    git_commit = str(log_sum.get("git_commit") or "")
    anticipate_frames = int(log_sum.get("anticipate_frames") or 0)
    selfdrived_lag_count = int(log_sum.get("selfdrived_lag_count") or 0)
    modeld_lag_count = int(log_sum.get("modeld_lag_count") or 0)
    controls_mismatch_count = int(log_sum.get("controls_mismatch_count") or 0)
    process_not_running_count = int(log_sum.get("process_not_running_count") or 0)
    watchdog_disabled_count = max(int(log_sum.get("watchdog_disabled_count") or 0), replay_wd_disabled_count)
    safety_trip_count = max(int(log_sum.get("safety_trip_count") or 0), replay_safety_trip_count)
    telemetry_summary = {
      "frames_processed": frames_processed,
      "max_cpu_temp_c": float(log_sum.get("max_cpu_temp_c") or 0.0),
      "max_modeld_exec_ms": float(log_sum.get("max_modeld_exec_ms") or 0.0),
      "max_modeld_frame_age": int(log_sum.get("max_modeld_frame_age") or 0),
      "truncated": bool(log_sum.get("truncated", False)),
      "reason_counts": dict(reason_counts),
    }

    self.db.upsert_segment(
      seg_id,
      route_id=r_id,
      status=status,
      hard_case_count=hard_case_count,
      miles=round(miles, 4),
      archived_path=archived_path,
      pruned=pruned,
      voltage_mv=voltage_mv,
      git_commit=git_commit,
      anticipate_frames=anticipate_frames,
      selfdrived_lag_count=selfdrived_lag_count,
      modeld_lag_count=modeld_lag_count,
      controls_mismatch_count=controls_mismatch_count,
      process_not_running_count=process_not_running_count,
      watchdog_disabled_count=watchdog_disabled_count,
      safety_trip_count=safety_trip_count,
      telemetry=telemetry_summary,
    )

    return SegmentMineSummary(
      segment_id=seg_id,
      route_id=r_id,
      frames_processed=frames_processed,
      miles=miles,
      hard_case_count=hard_case_count,
      reason_counts=reason_counts,
      clips=clips,
      status=status,
      archived_path=archived_path,
      pruned=pruned,
    )


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="CPU-only Hard-Case Miner for Maverick Flywheel.")
  parser.add_argument("segment_dir", type=Path, help="Path to pulled route segment directory")
  parser.add_argument("--segment-id", type=str, default=None, help="Explicit segment ID (defaults to folder name)")
  parser.add_argument("--hot-root", type=Path, default=None, help="Override Flywheel hot SSD root")
  parser.add_argument("--cold-root", type=Path, default=None, help="Override cold archive routes root")
  parser.add_argument("--model", type=Path, default=None, help="Override Stage-1 ONNX model path")
  parser.add_argument("--osm", type=Path, default=None, help="Override WA OSM SQLite index path")
  parser.add_argument("--no-prune", action="store_true", help="Keep raw inbox segment files after mining")
  args = parser.parse_args(argv)

  overrides: dict[str, Any] = {}
  if args.hot_root is not None:
    overrides["hot_root"] = args.hot_root
  if args.cold_root is not None:
    overrides["cold_routes_root"] = args.cold_root
  cfg = FlywheelConfig.from_env(**overrides)
  miner_cfg = MinerConfig(prune_inbox=not args.no_prune)

  with FlywheelDB(cfg.db_path) as db:
    miner = HardCaseMiner(
      db,
      cfg,
      miner_cfg=miner_cfg,
      stage1_model_path=args.model,
      osm_index_path=args.osm,
    )
    summary = miner.mine_segment(args.segment_dir, segment_id=args.segment_id)
  print(json.dumps(summary.to_dict(), indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
