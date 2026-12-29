"""Manage the Streamlit session and the shared segmentation model."""

import hashlib
import json
from io import BytesIO
from threading import Lock

import streamlit as st

from src.core import CHECKPOINT, ROOT, detector
from src.core.detector import LOG, model_path, read_image, setting
from src.core.publication import RESULTS, recover
from src.core.segmentation import (
    CHECKPOINTS,
    DEFAULT_SAM,
    fetch_base,
    load_sam,
    segment_boxes,
)
from src.data.common import file_sha256
from src.evaluation.records import scores


@st.cache_data(max_entries=1, show_spinner=False)
def _verified_digest(path, identity, expected):
    if file_sha256(path) != expected:
        raise ValueError("Published detector and metrics differ. Restore the matching files.")
    return expected


def active_report():
    """Only show test results for the matching published detector."""
    recover(ROOT)
    report = ROOT / RESULTS / "metrics.json"
    if not report.exists() or model_path() != CHECKPOINT:
        return None
    record = json.loads(report.read_text(encoding="utf-8"))
    stats = CHECKPOINT.stat()
    identity = (stats.st_ino, stats.st_mtime_ns, stats.st_ctime_ns, stats.st_size)
    _verified_digest(CHECKPOINT, identity, record["weights_sha256"])
    record["metrics"] = scores(record["metrics"])
    return record


def prediction(data, revision=None):
    """Retain just one image and its boxes in the current viewer's session."""
    path = model_path()
    stats = path.stat()
    key = (hashlib.sha256(data).digest(), path, stats.st_mtime_ns, stats.st_size, revision)
    previous = st.session_state.get("prediction")
    if previous is None or previous[0] != key:
        st.session_state.pop("prediction", None)
        st.session_state.pop("segments", None)
        image = read_image(BytesIO(data))
        boxes = detector.predict(image, path, stats.st_mtime_ns, stats.st_size, revision)
        st.session_state.prediction = (key, image, boxes)
    return st.session_state.prediction[1:]


@st.cache_resource(max_entries=1, show_spinner="Loading Segment Anything…")
def cached_sam(path, variant, device, modified_ns, size):
    return load_sam(path, variant, device), Lock()


def segment_photo(image, boxes):
    """Run SAM for each photo with detections. Withhold mask exports on failure."""
    variant = setting("SAM_VARIANT", "vit_b")
    if variant not in CHECKPOINTS:
        st.error("Check SAM_VARIANT. Choose vit_b, vit_l or vit_h.")
        return None
    path = (ROOT / setting("SAM_CHECKPOINT", ROOT / "models" / CHECKPOINTS[variant])).resolve()
    device = setting("SAM_DEVICE", "auto")
    try:
        if not path.is_file():
            if variant != "vit_b" or path != DEFAULT_SAM:
                st.warning(
                    "SAM weights missing. Check SAM_CHECKPOINT and SAM_VARIANT. Box preview only."
                )
                return None
            if st.session_state.get("download_failed") and not st.button(
                "Retry SAM download", width="stretch"
            ):
                st.warning(
                    "SAM weights required. Install ViT-B in models/ or retry. Box preview only."
                )
                return None
            st.session_state.download_failed = True
            with st.spinner("Preparing SAM ViT-B · downloading and checking 375 MB…"):
                fetch_base()
            st.session_state.pop("download_failed", None)

        stat = path.stat()
        key = (
            st.session_state.prediction[0],
            path,
            variant,
            device,
            stat.st_mtime_ns,
            stat.st_size,
        )
        saved = st.session_state.get("segments")
        if saved is None or saved[0] != key:
            st.session_state.pop("segments", None)
            model, lock = cached_sam(path, variant, device, stat.st_mtime_ns, stat.st_size)
            with st.spinner("Tracing aircraft outlines…"), lock:
                masks = segment_boxes(image, boxes, model)
            st.session_state.segments = (key, masks)
        st.badge("Step 2 · SAM masks ready", color="green", icon=":material/layers:")
        return st.session_state.segments[1]
    except Exception:  # noqa: BLE001 - keep model errors in the server log
        LOG.exception("SAM setup or segmentation failed")
        st.error(
            "SAM could not finish. Check the weights, device and available memory. Box preview only."
        )
        return None
