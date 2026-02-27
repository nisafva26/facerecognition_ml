# main.py
import os
import uuid
import io
import time
import logging
import traceback
from typing import Any, Dict, Optional, List, Tuple

import numpy as np
import boto3
import cv2

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from google.cloud import firestore, storage
from google.api_core.exceptions import FailedPrecondition
from insightface.app import FaceAnalysis

# ------------------------------------------------------------------------------
# Logging (Cloud Run friendly)
# ------------------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("wedding-ml-worker")

# ------------------------------------------------------------------------------
# FastAPI
# ------------------------------------------------------------------------------
app = FastAPI()

# ------------------------------------------------------------------------------
# Clients
# ------------------------------------------------------------------------------
db = firestore.Client()
gcs_client = storage.Client()

def _require_env(name: str) -> str:
    val = os.getenv(name)
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val

ML_BUCKET = _require_env("ML_BUCKET")

R2_ENDPOINT = _require_env("R2_ENDPOINT").rstrip("/")
R2_ACCESS_KEY_ID = _require_env("R2_ACCESS_KEY_ID")
R2_SECRET_ACCESS_KEY = _require_env("R2_SECRET_ACCESS_KEY")
R2_BUCKET = _require_env("R2_BUCKET")

# R2 (S3-compatible) client
s3 = boto3.client(
    "s3",
    endpoint_url=R2_ENDPOINT,
    aws_access_key_id=R2_ACCESS_KEY_ID,
    aws_secret_access_key=R2_SECRET_ACCESS_KEY,
)

# ------------------------------------------------------------------------------
# Matching knobs (tune via env without redeploying code)
# ------------------------------------------------------------------------------
MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.40"))  # cosine similarity
MATCH_MARGIN = float(os.getenv("MATCH_MARGIN", "0.05"))        # best - second best
MIN_DET_SCORE = float(os.getenv("MIN_DET_SCORE", "0.60"))      # quality gate
MAX_PROFILE_EMBEDS = int(os.getenv("MAX_PROFILE_EMBEDS", "5")) # keep last N embeddings per user
PROFILE_CACHE_TTL_SEC = int(os.getenv("PROFILE_CACHE_TTL_SEC", "30"))

# ------------------------------------------------------------------------------
# Lazy-loaded InsightFace model
# ------------------------------------------------------------------------------
_face_app: Optional[FaceAnalysis] = None

def get_face_app() -> FaceAnalysis:
    global _face_app
    if _face_app is None:
        t0 = time.time()
        logger.info("Loading InsightFace model (buffalo_l) on CPU...")
        fa = FaceAnalysis(name="buffalo_l")
        fa.prepare(ctx_id=-1)  # CPU
        _face_app = fa
        logger.info("InsightFace ready in %.2fs", time.time() - t0)
    return _face_app

# ------------------------------------------------------------------------------
# Helpers (GCS)
# ------------------------------------------------------------------------------
def _save_embedding_npy_to_gcs(wedding_id: str, face_id: str, embedding: np.ndarray) -> str:
    """
    Saves embedding as a .npy file to GCS.
    Returns the GCS object name (blob path).
    """
    bucket = gcs_client.bucket(ML_BUCKET)
    object_name = f"weddings/{wedding_id}/faces/{face_id}.npy"
    blob = bucket.blob(object_name)

    buf = io.BytesIO()
    np.save(buf, embedding.astype(np.float32))
    buf.seek(0)

    blob.upload_from_file(buf, content_type="application/octet-stream")
    return object_name

def _load_embedding_npy_from_gcs(object_name: str) -> np.ndarray:
    bucket = gcs_client.bucket(ML_BUCKET)
    blob = bucket.blob(object_name)

    data = blob.download_as_bytes()
    buf = io.BytesIO(data)
    emb = np.load(buf).astype(np.float32)
    return emb

# ------------------------------------------------------------------------------
# Firestore safe update
# ------------------------------------------------------------------------------
def _safe_update_media_index(media_index_ref, payload: Dict[str, Any]) -> None:
    try:
        media_index_ref.update(payload)
    except Exception as e:
        logger.exception("Failed to update mediaIndex doc payload=%s err=%s", payload, e)

def _timed(msg: str):
    class _T:
        def __enter__(self):
            self.t0 = time.time()
            logger.info("%s ...", msg)
            return self
        def __exit__(self, exc_type, exc, tb):
            dt = time.time() - self.t0
            if exc_type:
                logger.error("%s failed in %.2fs", msg, dt)
            else:
                logger.info("%s done in %.2fs", msg, dt)
    return _T()

@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled error: %s\n%s", exc, traceback.format_exc())
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})

# ------------------------------------------------------------------------------
# Matching math
# ------------------------------------------------------------------------------
def _l2_normalize(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float32)
    n = np.linalg.norm(v) + 1e-12
    return v / n

def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    # assume normalized
    return float(np.dot(a, b))

# ------------------------------------------------------------------------------
# Profile cache (in-memory per container)
# ------------------------------------------------------------------------------
_profile_cache: Dict[str, Any] = {
    "ts": 0.0,
    "wedding_id": None,
    "profiles": None,  # Dict[uid] = List[np.ndarray normalized]
}

def _get_profiles_cached(wedding_id: str, req_id: str) -> Dict[str, List[np.ndarray]]:
    now = time.time()
    if (
        _profile_cache["profiles"] is not None
        and _profile_cache["wedding_id"] == wedding_id
        and (now - _profile_cache["ts"]) < PROFILE_CACHE_TTL_SEC
    ):
        return _profile_cache["profiles"]

    with _timed(f"[{req_id}] load faceProfiles"):
        profiles_ref = db.collection("weddings").document(wedding_id).collection("faceProfiles")
        snaps = list(profiles_ref.stream())

        profiles: Dict[str, List[np.ndarray]] = {}
        total_paths = 0

        for s in snaps:
            uid = s.id
            doc = s.to_dict() or {}
            paths = doc.get("embeddingPaths") or []
            if not isinstance(paths, list) or len(paths) == 0:
                continue

            emb_list: List[np.ndarray] = []
            for p in paths[:MAX_PROFILE_EMBEDS]:
                try:
                    emb = _load_embedding_npy_from_gcs(p)
                    emb_list.append(_l2_normalize(emb))
                except Exception as e:
                    logger.warning("[%s] profile uid=%s failed to load embedding %s err=%s", req_id, uid, p, e)

            if emb_list:
                profiles[uid] = emb_list
                total_paths += len(emb_list)

        logger.info("[%s] loaded profiles users=%d embeddings=%d", req_id, len(profiles), total_paths)

    _profile_cache["ts"] = now
    _profile_cache["wedding_id"] = wedding_id
    _profile_cache["profiles"] = profiles
    return profiles

def _invalidate_profile_cache(wedding_id: str):
    if _profile_cache.get("wedding_id") == wedding_id:
        _profile_cache["profiles"] = None
        _profile_cache["ts"] = 0.0

# ------------------------------------------------------------------------------
# Enrollment (append embedding path to faceProfiles/{uid})
# ------------------------------------------------------------------------------
@firestore.transactional
def _tx_append_profile_embedding(
    transaction: firestore.Transaction,
    profile_ref,
    embedding_path: str,
) -> None:
    snap = profile_ref.get(transaction=transaction)
    if snap.exists:
        doc = snap.to_dict() or {}
        paths = doc.get("embeddingPaths") or []
        if not isinstance(paths, list):
            paths = []
    else:
        paths = []

    # de-dupe
    if embedding_path in paths:
        new_paths = paths
    else:
        new_paths = paths + [embedding_path]

    # keep last N
    if len(new_paths) > MAX_PROFILE_EMBEDS:
        new_paths = new_paths[-MAX_PROFILE_EMBEDS:]

    payload = {
        "embeddingPaths": new_paths,
        "updatedAt": firestore.SERVER_TIMESTAMP,
    }
    if not snap.exists:
        payload["createdAt"] = firestore.SERVER_TIMESTAMP

    transaction.set(profile_ref, payload, merge=True)

# ------------------------------------------------------------------------------
# Tag write (idempotent per user+pointerId)
# ------------------------------------------------------------------------------
def _write_user_tag(
    wedding_id: str,
    uid: str,
    pointer_id: str,
    event_id: str,
    media_id: str,
    best_score: float,
    matched_face_ids: List[str],
    r2_key: str,
) -> None:
    tag_ref = (
        db.collection("weddings")
        .document(wedding_id)
        .collection("userTags")
        .document(uid)
        .collection("media")
        .document(pointer_id)
    )

    tag_ref.set(
        {
            "weddingId": wedding_id,
            "uid": uid,
            "pointerId": pointer_id,
            "eventId": event_id,
            "mediaId": media_id,
            "r2Key": r2_key,
            "bestScore": float(best_score),
            "faceIds": matched_face_ids,
            "taggedAt": firestore.SERVER_TIMESTAMP,
        },
        merge=True,
    )

# ------------------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"ok": True}

@app.post("/indexMedia")
async def index_media(request: Request):
    req_id = str(uuid.uuid4())[:8]

    try:
        data = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    wedding_id = data.get("weddingId")
    pointer_id = data.get("pointerId")

    if not wedding_id or not pointer_id:
        raise HTTPException(status_code=400, detail="Missing weddingId or pointerId")

    logger.info("[%s] /indexMedia start weddingId=%s pointerId=%s", req_id, wedding_id, pointer_id)

    media_index_ref = (
        db.collection("weddings")
        .document(wedding_id)
        .collection("mediaIndex")
        .document(pointer_id)
    )

    # -----------------------------
    # Transaction lock: pending -> processing
    # -----------------------------
    @firestore.transactional
    def lock_pending_to_processing(transaction) -> Optional[Dict[str, Any]]:
        snap = media_index_ref.get(transaction=transaction)
        if not snap.exists:
            raise HTTPException(status_code=404, detail="mediaIndex not found")

        doc = snap.to_dict() or {}
        status = doc.get("indexStatus")
        if status != "pending":
            return None

        transaction.update(
            media_index_ref,
            {"indexStatus": "processing", "processingAt": firestore.SERVER_TIMESTAMP},
        )
        return doc

    try:
        with _timed(f"[{req_id}] lock pending->processing"):
            tx = db.transaction()
            media_index = lock_pending_to_processing(tx)
    except FailedPrecondition:
        logger.warning("[%s] Transaction contention - skipped", req_id)
        return {"status": "skipped", "reason": "contention"}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("[%s] Lock failed: %s", req_id, e)
        raise HTTPException(status_code=500, detail=f"Lock failed: {e}")

    if media_index is None:
        logger.info("[%s] Not pending - skipped", req_id)
        return {"status": "skipped", "reason": "not pending"}

    # -----------------------------
    # Validate doc fields
    # -----------------------------
    media_type = media_index.get("type")
    if media_type != "image":
        logger.info("[%s] Not an image (type=%s) - skipped", req_id, media_type)
        _safe_update_media_index(media_index_ref, {"indexStatus": "skipped", "skipReason": "not image"})
        return {"status": "skipped", "reason": "not image"}

    r2_key = media_index.get("r2Key")
    event_id = media_index.get("eventId")
    media_id = media_index.get("mediaId")

    if not r2_key or not event_id or not media_id:
        logger.error("[%s] Missing fields r2Key/eventId/mediaId in mediaIndex", req_id)
        _safe_update_media_index(media_index_ref, {"indexStatus": "failed", "failReason": "Missing r2Key/eventId/mediaId"})
        raise HTTPException(status_code=400, detail="Missing r2Key/eventId/mediaId in mediaIndex")

    # Enrollment flags (OPTION 1 approach)
    is_enrollment = bool(media_index.get("isEnrollment") is True)
    enroll_uid = media_index.get("enrollUid")

    logger.info(
        "[%s] Doc ok eventId=%s mediaId=%s isEnrollment=%s enrollUid=%s",
        req_id, event_id, media_id, is_enrollment, enroll_uid
    )

    if is_enrollment and not enroll_uid:
        logger.warning("[%s] isEnrollment=true but enrollUid missing. Treating as normal image.", req_id)
        is_enrollment = False

    # -----------------------------
    # Download from R2
    # -----------------------------
    tmp_path = f"/tmp/{uuid.uuid4()}.img"
    try:
        with _timed(f"[{req_id}] download R2 -> {tmp_path}"):
            s3.download_file(R2_BUCKET, r2_key, tmp_path)
    except Exception as e:
        logger.exception("[%s] R2 download failed: %s", req_id, e)
        _safe_update_media_index(media_index_ref, {"indexStatus": "failed", "failReason": f"R2 download failed: {e}"})
        raise HTTPException(status_code=500, detail=f"R2 download failed: {e}")

    # -----------------------------
    # Read image (OpenCV)
    # -----------------------------
    with _timed(f"[{req_id}] cv2.imread"):
        image = cv2.imread(tmp_path)

    if image is None:
        logger.error("[%s] cv2.imread returned None", req_id)
        _safe_update_media_index(media_index_ref, {"indexStatus": "failed", "failReason": "cv2.imread returned None"})
        raise HTTPException(status_code=400, detail="Invalid image or unsupported format")

    logger.info("[%s] Image loaded shape=%s dtype=%s", req_id, getattr(image, "shape", None), getattr(image, "dtype", None))

    # -----------------------------
    # Face detection + embeddings
    # -----------------------------
    try:
        with _timed(f"[{req_id}] insightface.get"):
            faces = get_face_app().get(image)
    except Exception as e:
        logger.exception("[%s] InsightFace failed: %s", req_id, e)
        _safe_update_media_index(media_index_ref, {"indexStatus": "failed", "failReason": f"InsightFace failed: {e}"})
        raise HTTPException(status_code=500, detail=f"InsightFace failed: {e}")

    logger.info("[%s] Faces detected=%d", req_id, len(faces))

    # -----------------------------
    # Write faceIndex + embeddings
    # -----------------------------
    faces_written = 0
    face_errors = 0

    # Keep in-memory face records for matching & enrollment
    # Each: (face_id, normalized_embedding, det_score)
    face_records: List[Tuple[str, np.ndarray, float]] = []

    for idx, f in enumerate(faces):
        try:
            det_score = float(getattr(f, "det_score", 0.0) or 0.0)
            emb_raw = np.array(getattr(f, "embedding", None), dtype=np.float32)
            if emb_raw is None or emb_raw.size == 0:
                raise RuntimeError("Missing embedding")
            emb_norm = _l2_normalize(emb_raw)

            bbox = getattr(f, "bbox", None)
            face_id = str(uuid.uuid4())

            with _timed(f"[{req_id}] save embedding face[{idx}]"):
                embedding_path = _save_embedding_npy_to_gcs(wedding_id, face_id, emb_raw)

            with _timed(f"[{req_id}] write faceIndex face[{idx}]"):
                db.collection("weddings").document(wedding_id).collection("faceIndex").document(face_id).set(
                    {
                        "weddingId": wedding_id,
                        "eventId": event_id,
                        "mediaId": media_id,
                        "r2Key": r2_key,
                        "pointerId": pointer_id,
                        "bbox": bbox.tolist() if bbox is not None else None,
                        "embeddingPath": embedding_path,
                        "createdAt": firestore.SERVER_TIMESTAMP,
                        "quality": {"detConf": det_score},
                    }
                )

            face_records.append((face_id, emb_norm, det_score))
            faces_written += 1

        except Exception as e:
            face_errors += 1
            logger.exception("[%s] Failed to write face[%d]: %s", req_id, idx, e)

    # If no faces written, still mark done (nothing to match)
    if not face_records:
        _safe_update_media_index(
            media_index_ref,
            {
                "indexStatus": "done",
                "indexedAt": firestore.SERVER_TIMESTAMP,
                "facesDetected": len(faces),
                "facesWritten": faces_written,
                "facesErrors": face_errors,
                "match": {"taggedUsers": 0},
            },
        )
        return {"status": "ok", "facesDetected": len(faces), "facesWritten": faces_written, "facesErrors": face_errors, "taggedUsers": 0}

    # -----------------------------
    # Enrollment: pick best face & add embeddingPath to faceProfiles/{enrollUid}
    # -----------------------------
    if is_enrollment and enroll_uid:
        try:
            # Choose best face by det_score
            best_face_id, best_emb_norm, best_det = sorted(face_records, key=lambda x: x[2], reverse=True)[0]

            if best_det < MIN_DET_SCORE:
                logger.warning("[%s] enrollment face det_score too low %.3f < %.3f. Skipping enrollment.", req_id, best_det, MIN_DET_SCORE)
            else:
                # get embeddingPath from faceIndex we wrote (read 1 doc)
                face_doc = (
                    db.collection("weddings")
                    .document(wedding_id)
                    .collection("faceIndex")
                    .document(best_face_id)
                    .get()
                )
                face_data = face_doc.to_dict() or {}
                emb_path = face_data.get("embeddingPath")

                if not emb_path:
                    logger.warning("[%s] enrollment could not find embeddingPath for best_face_id=%s", req_id, best_face_id)
                else:
                    profile_ref = (
                        db.collection("weddings")
                        .document(wedding_id)
                        .collection("faceProfiles")
                        .document(enroll_uid)
                    )

                    with _timed(f"[{req_id}] enroll append embedding -> faceProfiles/{enroll_uid}"):
                        tx2 = db.transaction()
                        _tx_append_profile_embedding(tx2, profile_ref, emb_path)

                    _invalidate_profile_cache(wedding_id)
                    logger.info("[%s] enrollment updated faceProfiles uid=%s path=%s", req_id, enroll_uid, emb_path)

        except Exception as e:
            logger.exception("[%s] enrollment failed (continuing): %s", req_id, e)

    # -----------------------------
    # Matching: compare each detected face vs all profiles
    # Writes: weddings/{weddingId}/userTags/{uid}/media/{pointerId}
    # -----------------------------
    tagged_users = 0
    match_results: List[Dict[str, Any]] = []

    profiles = _get_profiles_cached(wedding_id, req_id)  # uid -> [emb_norm...]

    if not profiles:
        logger.info("[%s] No profiles enrolled yet. Skipping matching.", req_id)
    else:
        # For each profile, keep best score across all faces in this photo
        best_for_uid: Dict[str, Dict[str, Any]] = {}

        with _timed(f"[{req_id}] match faces -> profiles"):
            for face_id, face_emb, det_score in face_records:
                if det_score < MIN_DET_SCORE:
                    continue

                # Compute best user for this face
                best_uid = None
                best_score = -1.0
                second_score = -1.0

                for uid, emb_list in profiles.items():
                    # best across this user's multiple embeddings
                    s = max(_cosine_sim(face_emb, e) for e in emb_list)
                    if s > best_score:
                        second_score = best_score
                        best_score = s
                        best_uid = uid
                    elif s > second_score:
                        second_score = s

                margin = best_score - second_score

                if best_uid and best_score >= MATCH_THRESHOLD and margin >= MATCH_MARGIN:
                    # accumulate per-uid best across faces
                    cur = best_for_uid.get(best_uid)
                    if (cur is None) or (best_score > cur["bestScore"]):
                        best_for_uid[best_uid] = {
                            "bestScore": float(best_score),
                            "faceIds": [face_id],
                        }
                    else:
                        # add face id
                        if face_id not in cur["faceIds"]:
                            cur["faceIds"].append(face_id)

                # Debug log for this face
                logger.info(
                    "[%s] face=%s det=%.3f bestUid=%s best=%.3f second=%.3f margin=%.3f",
                    req_id, face_id, det_score, best_uid, best_score, second_score, margin
                )

        # Write tags
        for uid, payload in best_for_uid.items():
            try:
                _write_user_tag(
                    wedding_id=wedding_id,
                    uid=uid,
                    pointer_id=pointer_id,
                    event_id=event_id,
                    media_id=media_id,
                    best_score=payload["bestScore"],
                    matched_face_ids=payload["faceIds"],
                    r2_key=r2_key,
                )
                tagged_users += 1
                match_results.append({"uid": uid, "bestScore": payload["bestScore"], "faces": len(payload["faceIds"])})
            except Exception as e:
                logger.exception("[%s] failed writing userTag uid=%s: %s", req_id, uid, e)

    # -----------------------------
    # Mark done
    # -----------------------------
    _safe_update_media_index(
        media_index_ref,
        {
            "indexStatus": "done",
            "indexedAt": firestore.SERVER_TIMESTAMP,
            "facesDetected": len(faces),
            "facesWritten": faces_written,
            "facesErrors": face_errors,
            "match": {
                "taggedUsers": tagged_users,
                "threshold": MATCH_THRESHOLD,
                "margin": MATCH_MARGIN,
                "minDetScore": MIN_DET_SCORE,
            },
        },
    )

    logger.info(
        "[%s] /indexMedia ok facesDetected=%d facesWritten=%d facesErrors=%d taggedUsers=%d results=%s",
        req_id, len(faces), faces_written, face_errors, tagged_users, match_results
    )

    # Cleanup temp file (best effort)
    try:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    except Exception:
        pass

    return {
        "status": "ok",
        "facesDetected": len(faces),
        "facesWritten": faces_written,
        "facesErrors": face_errors,
        "taggedUsers": tagged_users,
        "results": match_results,
    }