def build_asr_request_payload(args):
    import uuid

    audio_input = args[0] if len(args) > 0 else None
    session_id = args[1] if len(args) > 1 else None
    title = args[2] if len(args) > 2 else None
    category = args[3] if len(args) > 3 else None
    source_type = args[4] if len(args) > 4 else None

    if isinstance(audio_input, list):
        audio_input = audio_input[0] if audio_input else None
    if isinstance(session_id, list):
        session_id = session_id[0] if session_id else None
    if isinstance(title, list):
        title = title[0] if title else None
    if isinstance(category, list):
        category = category[0] if category else None
    if isinstance(source_type, list):
        source_type = source_type[0] if source_type else None

    if not audio_input or not isinstance(audio_input, str):
        raise ValueError("audio_input must be a non-empty base64 string.")

    resolved_session_id = str(session_id).strip() if session_id else str(uuid.uuid4())
    resolved_title = str(title).strip() if title else ""
    resolved_category = str(category).strip() if category else ""
    resolved_source_type = str(source_type).strip() if source_type else "base64"

    payload = {
        "session_id": resolved_session_id,
        "audio_base64": audio_input.strip(),
        "encoding": "base64",
        "diarization": {
            "enabled": True,
            "speaker_labels": True,
        },
        "metadata": {
            "title": resolved_title,
            "category": resolved_category,
            "source_type": resolved_source_type,
        },
    }

    return {
        "asr_request_json": payload,
    }


def call_assisto_asr(args):
    import json
    import os
    import urllib.error
    import urllib.request

    payload = args[0] if len(args) > 0 else None
    if isinstance(payload, list):
        payload = payload[0] if payload else None

    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON string in ASR payload: {exc}")

    if not isinstance(payload, dict) or not payload:
        raise ValueError("payload must be a non-empty dictionary.")

    endpoint = os.environ.get("ASSISTO_ASR_ENDPOINT") or payload.pop("endpoint", None)
    if not endpoint:
        raise ValueError("Assisto ASR endpoint is not configured in ASSISTO_ASR_ENDPOINT or payload.")

    api_key = os.environ.get("ASSISTO_API_KEY", "")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    if "diarization" not in payload:
        payload["diarization"] = {"enabled": True, "speaker_labels": True}
    elif isinstance(payload["diarization"], dict):
        payload["diarization"]["enabled"] = True

    request_body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(endpoint, data=request_body, headers=headers, method="POST")

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw_body = resp.read().decode("utf-8")
            asr_response = json.loads(raw_body) if raw_body else {}
    except urllib.error.HTTPError as exc:
        err_detail = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        raise ValueError(f"Assisto ASR HTTP error {exc.code}: {err_detail}")
    except urllib.error.URLError as exc:
        raise ValueError(f"Assisto ASR connection error: {exc.reason}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"Assisto ASR returned invalid JSON: {exc}")

    return {
        "asr_response": asr_response,
    }


def compute_acoustic_metrics(args):
    import json

    raw_input = args[0] if len(args) > 0 else None
    if isinstance(raw_input, list):
        if len(raw_input) == 1 and isinstance(raw_input[0], (list, dict, str)):
            raw_input = raw_input[0]

    if isinstance(raw_input, str):
        try:
            raw_input = json.loads(raw_input)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON string for speaker_turns: {exc}")

    if raw_input is None:
        raise ValueError("speaker_turns input is required.")

    transcript = ""
    if isinstance(raw_input, dict):
        transcript = str(raw_input.get("transcript", "")).strip()
        turns = raw_input.get("speaker_turns") or raw_input.get("turns") or []
    elif isinstance(raw_input, list):
        turns = raw_input
    else:
        raise ValueError("speaker_turns must be a list of turns or a dict containing speaker_turns.")

    normalized_turns = []
    intervals = []
    confidences = []

    for idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        start_ms = int(round(float(turn.get("start_ms", 0))))
        end_ms = int(round(float(turn.get("end_ms", start_ms))))
        if end_ms < start_ms:
            end_ms = start_ms

        conf = turn.get("confidence")
        if conf is not None:
            conf_val = float(conf)
            confidences.append(conf_val)
        else:
            conf_val = 0.0

        speaker = str(turn.get("speaker") or f"Speaker {(idx % 2) + 1}").strip()
        text = str(turn.get("text", "")).strip()
        turn_index = int(turn.get("turn_index", idx))

        normalized_turns.append({
            "turn_index": turn_index,
            "speaker": speaker,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "text": text,
            "confidence": conf_val,
        })
        intervals.append((start_ms, end_ms))

    normalized_turns.sort(key=lambda t: (t["start_ms"], t["turn_index"]))

    if not transcript and normalized_turns:
        transcript = " ".join(t["text"] for t in normalized_turns if t["text"]).strip()

    if intervals:
        intervals.sort(key=lambda pair: pair[0])
        merged = [intervals[0]]
        for cur_start, cur_end in intervals[1:]:
            prev_start, prev_end = merged[-1]
            if cur_start <= prev_end:
                merged[-1] = (prev_start, max(prev_end, cur_end))
            else:
                merged.append((cur_start, cur_end))

        min_start = min(pair[0] for pair in intervals)
        max_end = max(pair[1] for pair in intervals)
        duration_ms = max(0, max_end - min_start)
        speech_ms = sum(max(0, end - start) for start, end in merged)
        silence_ms = max(0, duration_ms - speech_ms)
    else:
        duration_ms = 0
        speech_ms = 0
        silence_ms = 0

    if confidences:
        avg_conf = sum(confidences) / len(confidences)
        if avg_conf <= 1.0:
            avg_conf *= 100.0
        clarity_score = max(0, min(100, int(round(avg_conf))))
    else:
        clarity_score = 0

    return {
        "acoustic_metrics": {
            "transcript": transcript,
            "speaker_turns": normalized_turns,
            "duration_ms": duration_ms,
            "silence_ms": silence_ms,
            "speech_ms": speech_ms,
            "clarity_score": clarity_score,
        }
    }


def classify_emotions(args):
    import json
    import math
    import os
    import urllib.error
    import urllib.request

    EMOTIONS = ["Happy", "Excited", "Emotional", "Sad", "Angry", "Calm"]

    raw_input = args[0] if len(args) > 0 else None
    if isinstance(raw_input, list):
        if len(raw_input) == 1 and isinstance(raw_input[0], (list, dict, str)):
            raw_input = raw_input[0]

    if isinstance(raw_input, str):
        try:
            raw_input = json.loads(raw_input)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON string in classify_emotions input: {exc}")

    if raw_input is None:
        raise ValueError("speaker_turns input is required for emotion classification.")

    if isinstance(raw_input, dict):
        turns = raw_input.get("speaker_turns") or raw_input.get("turns") or []
    elif isinstance(raw_input, list):
        turns = raw_input
    else:
        raise ValueError("Expected speaker_turns list or dict containing speaker_turns.")

    def _normalize_label(raw_label):
        if not raw_label:
            return None
        cleaned = str(raw_label).strip().lower()
        for em in EMOTIONS:
            if em.lower() == cleaned:
                return em
        return None

    def _classify_from_features(turn):
        scores = {em: 0.0 for em in EMOTIONS}
        existing = _normalize_label(turn.get("emotion") or turn.get("acoustic_emotion"))
        if existing:
            scores[existing] += 3.0

        raw_probs = turn.get("emotion_scores") or turn.get("acoustic_features") or {}
        if isinstance(raw_probs, dict):
            for k, v in raw_probs.items():
                matched = _normalize_label(k)
                if matched and isinstance(v, (int, float)):
                    scores[matched] += float(v)

        text = str(turn.get("text", ""))
        start_ms = float(turn.get("start_ms", 0))
        end_ms = float(turn.get("end_ms", start_ms))
        dur_sec = max(0.1, (end_ms - start_ms) / 1000.0)
        words = [w for w in text.split() if w]
        speech_rate = len(words) / dur_sec

        exclamations = text.count("!")
        questions = text.count("?")
        ellipses = text.count("...")
        upper_chars = sum(1 for c in text if c.isupper())
        alpha_chars = sum(1 for c in text if c.isalpha())
        upper_ratio = (upper_chars / alpha_chars) if alpha_chars > 0 else 0.0

        pitch_hz = float(raw_probs.get("pitch_hz", 0)) if isinstance(raw_probs, dict) else 0.0
        energy_db = float(raw_probs.get("energy_db", 0)) if isinstance(raw_probs, dict) else 0.0

        if exclamations > 0 or speech_rate > 3.2 or pitch_hz > 220:
            scores["Excited"] += 1.2 + 0.4 * exclamations
        if upper_ratio > 0.35 or energy_db > -10.0 and exclamations > 0:
            scores["Angry"] += 1.4 + upper_ratio
        if ellipses > 0 or speech_rate < 1.3 or (0 < pitch_hz < 130):
            scores["Sad"] += 1.1 + 0.5 * ellipses
        if questions > 0 and ellipses > 0:
            scores["Emotional"] += 1.1
        if exclamations == 1 and upper_ratio < 0.25 and speech_rate >= 2.0:
            scores["Happy"] += 1.1
        if exclamations == 0 and upper_ratio < 0.2 and 1.3 <= speech_rate <= 2.8:
            scores["Calm"] += 1.2

        if max(scores.values()) <= 0.0:
            scores["Calm"] = 1.0

        best_emotion = max(EMOTIONS, key=lambda e: scores[e])
        return best_emotion, scores

    emotion_endpoint = os.environ.get("ASSISTO_EMOTION_ENDPOINT")
    remote_predictions = {}
    if emotion_endpoint and turns:
        api_key = os.environ.get("ASSISTO_API_KEY", "")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req_data = json.dumps({"speaker_turns": turns, "emotions": EMOTIONS}).encode("utf-8")
        req = urllib.request.Request(emotion_endpoint, data=req_data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                resp_json = json.loads(resp.read().decode("utf-8"))
                pred_list = resp_json.get("predictions") or resp_json.get("speaker_turns") or []
                for idx, item in enumerate(pred_list):
                    if isinstance(item, dict):
                        t_idx = int(item.get("turn_index", idx))
                        remote_predictions[t_idx] = item
        except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError):
            remote_predictions = {}

    enriched_turns = []
    emotion_labels = []
    weighted_totals = {em: 0.0 for em in EMOTIONS}

    for idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        t_idx = int(turn.get("turn_index", idx))
        merged_turn = dict(turn)
        if t_idx in remote_predictions:
            merged_turn.update(remote_predictions[t_idx])

        label, turn_scores = _classify_from_features(merged_turn)
        start_ms = float(merged_turn.get("start_ms", 0))
        end_ms = float(merged_turn.get("end_ms", start_ms))
        weight = max(1.0, end_ms - start_ms)

        weighted_totals[label] += weight
        merged_turn["acoustic_emotion"] = label
        enriched_turns.append(merged_turn)
        emotion_labels.append({
            "turn_index": t_idx,
            "speaker": merged_turn.get("speaker", f"Speaker {(idx % 2) + 1}"),
            "acoustic_emotion": label,
        })

    total_weight = sum(weighted_totals.values())
    if total_weight > 0:
        raw_pcts = {em: (weighted_totals[em] / total_weight) * 100.0 for em in EMOTIONS}
        rounded_pcts = {em: round(raw_pcts[em], 2) for em in EMOTIONS}
        diff = round(100.0 - sum(rounded_pcts.values()), 2)
        dominant_emotion = max(EMOTIONS, key=lambda e: weighted_totals[e])
        rounded_pcts[dominant_emotion] = round(max(0.0, rounded_pcts[dominant_emotion] + diff), 2)
    else:
        dominant_emotion = "Calm"
        rounded_pcts = {em: (100.0 if em == "Calm" else 0.0) for em in EMOTIONS}

    emotion_distribution_json = json.dumps(rounded_pcts)

    return {
        "emotion_analysis": {
            "speaker_turns": enriched_turns,
            "emotion_labels": emotion_labels,
            "dominant_emotion": dominant_emotion,
            "emotion_distribution": emotion_distribution_json,
        }
    }


def build_llm_request_payload(args):
    import json

    turns_input = args[0] if len(args) > 0 else None
    labels_input = args[1] if len(args) > 1 else None

    if isinstance(turns_input, list):
        if len(turns_input) == 1 and isinstance(turns_input[0], (list, dict, str)):
            turns_input = turns_input[0]
    if isinstance(labels_input, list):
        if len(labels_input) == 1 and isinstance(labels_input[0], (list, dict, str)):
            labels_input = labels_input[0]

    if isinstance(turns_input, str):
        try:
            turns_input = json.loads(turns_input)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in speaker_turns input: {exc}")

    if isinstance(labels_input, str):
        try:
            labels_input = json.loads(labels_input)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in emotion_labels input: {exc}")

    if isinstance(turns_input, dict):
        turns = turns_input.get("speaker_turns") or []
        dominant_emotion = turns_input.get("dominant_emotion", "")
        emotion_distribution = turns_input.get("emotion_distribution", "{}")
    elif isinstance(turns_input, list):
        turns = turns_input
        dominant_emotion = ""
        emotion_distribution = "{}"
    else:
        raise ValueError("speaker_turns input must be a list or dict.")

    label_map = {}
    if isinstance(labels_input, dict):
        dominant_emotion = dominant_emotion or labels_input.get("dominant_emotion", "")
        if emotion_distribution == "{}":
            emotion_distribution = labels_input.get("emotion_distribution", "{}")
        raw_labels = labels_input.get("emotion_labels") or labels_input.get("speaker_turns") or []
    elif isinstance(labels_input, list):
        raw_labels = labels_input
    else:
        raw_labels = []

    for idx, item in enumerate(raw_labels):
        if isinstance(item, dict):
            t_idx = int(item.get("turn_index", idx))
            em = item.get("acoustic_emotion") or item.get("emotion")
            if em:
                label_map[t_idx] = em

    formatted_turns = []
    for idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        t_idx = int(turn.get("turn_index", idx))
        acoustic_em = turn.get("acoustic_emotion") or label_map.get(t_idx) or "Calm"
        formatted_turns.append({
            "turn_index": t_idx,
            "speaker": turn.get("speaker", f"Speaker {(idx % 2) + 1}"),
            "start_ms": turn.get("start_ms", 0),
            "end_ms": turn.get("end_ms", 0),
            "text": turn.get("text", ""),
            "acoustic_emotion": acoustic_em,
        })

    analysis_prompt = (
        "Analyze the following diarized transcript with per-turn acoustic emotion labels. "
        "Return a valid JSON object containing: "
        "1) 'turn_analyses': an array of objects with 'turn_index' (int), 'lexical_sentiment' "
        "(string: Positive, Negative, Neutral, or Mixed), 'has_subtext_conflict' (boolean indicating "
        "whether the spoken words conflict with the acoustic_emotion), and 'subtext_reasoning' (string); "
        "2) 'transcript_summary' (concise summary of the conversation); "
        "3) 'subtext_insight' (session-level insight into vocal vs. lexical alignment or tension); "
        "4) 'overall_sentiment' (Positive, Negative, Neutral, or Mixed); and "
        "5) 'polarity_score' (integer from -100 to 100)."
    )

    llm_payload = {
        "prompt": analysis_prompt,
        "dominant_emotion": dominant_emotion,
        "emotion_distribution": emotion_distribution,
        "speaker_turns": formatted_turns,
        "response_format": {"type": "json_object"},
    }

    return {
        "llm_request_json": llm_payload,
    }


def call_assisto_llm(args):
    import json
    import os
    import urllib.error
    import urllib.request

    payload = args[0] if len(args) > 0 else None
    if isinstance(payload, list):
        payload = payload[0] if payload else None

    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON string in LLM payload: {exc}")

    if not isinstance(payload, dict) or not payload:
        raise ValueError("payload must be a non-empty dictionary.")

    endpoint = os.environ.get("ASSISTO_LLM_ENDPOINT") or payload.pop("endpoint", None)
    if not endpoint:
        raise ValueError("Assisto LLM endpoint is not configured in ASSISTO_LLM_ENDPOINT or payload.")

    api_key = os.environ.get("ASSISTO_API_KEY", "")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request_body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(endpoint, data=request_body, headers=headers, method="POST")

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw_body = resp.read().decode("utf-8")
            llm_response = json.loads(raw_body) if raw_body else {}
    except urllib.error.HTTPError as exc:
        err_detail = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        raise ValueError(f"Assisto LLM HTTP error {exc.code}: {err_detail}")
    except urllib.error.URLError as exc:
        raise ValueError(f"Assisto LLM connection error: {exc.reason}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"Assisto LLM returned invalid JSON: {exc}")

    return {
        "llm_response": llm_response,
    }


def assemble_session_object(args):
    from datetime import datetime, timezone
    import json
    import uuid

    session_metadata = args[0] if len(args) > 0 else None
    transcript_data = args[1] if len(args) > 1 else None
    acoustic_metrics = args[2] if len(args) > 2 else None
    emotion_analysis = args[3] if len(args) > 3 else None
    llm_insights = args[4] if len(args) > 4 else None

    def _unwrap(val):
        if isinstance(val, list) and len(val) == 1 and isinstance(val[0], (dict, list, str)):
            val = val[0]
        if isinstance(val, str):
            try:
                return json.loads(val)
            except json.JSONDecodeError:
                return val
        return val

    session_metadata = _unwrap(session_metadata)
    transcript_data = _unwrap(transcript_data)
    acoustic_metrics = _unwrap(acoustic_metrics)
    emotion_analysis = _unwrap(emotion_analysis)
    llm_insights = _unwrap(llm_insights)

    if not isinstance(session_metadata, dict):
        session_metadata = {}
    if not isinstance(transcript_data, dict):
        transcript_data = {}
    if not isinstance(acoustic_metrics, dict):
        acoustic_metrics = {}
    if not isinstance(emotion_analysis, dict):
        emotion_analysis = {}
    if not isinstance(llm_insights, dict):
        llm_insights = {}

    session_id = str(
        session_metadata.get("session_id")
        or transcript_data.get("session_id")
        or uuid.uuid4()
    ).strip()

    title = str(session_metadata.get("title", "")).strip()
    category = str(session_metadata.get("category", "")).strip()
    source_type = str(session_metadata.get("source_type", "base64")).strip()

    transcript = str(
        acoustic_metrics.get("transcript")
        or transcript_data.get("transcript")
        or ""
    ).strip()

    duration_ms = int(acoustic_metrics.get("duration_ms", 0))
    silence_ms = int(acoustic_metrics.get("silence_ms", 0))
    speech_ms = int(acoustic_metrics.get("speech_ms", 0))
    clarity_score = max(0, min(100, int(acoustic_metrics.get("clarity_score", 0))))

    dominant_emotion = str(emotion_analysis.get("dominant_emotion", "Calm")).strip()
    raw_dist = emotion_analysis.get("emotion_distribution", "{}")
    emotion_distribution = raw_dist if isinstance(raw_dist, str) else json.dumps(raw_dist)

    transcript_summary = str(
        llm_insights.get("transcript_summary")
        or transcript_data.get("transcript_summary")
        or ""
    ).strip()
    subtext_insight = str(
        llm_insights.get("subtext_insight")
        or transcript_data.get("subtext_insight")
        or ""
    ).strip()
    overall_sentiment = str(
        llm_insights.get("overall_sentiment")
        or transcript_data.get("overall_sentiment")
        or "Neutral"
    ).strip()

    raw_polarity = llm_insights.get("polarity_score", transcript_data.get("polarity_score", 0))
    polarity_score = max(-100, min(100, int(round(float(raw_polarity)))))

    llm_turn_list = (
        llm_insights.get("turn_analyses")
        or llm_insights.get("speaker_turns")
        or transcript_data.get("turn_analyses")
        or []
    )
    llm_turn_map = {}
    if isinstance(llm_turn_list, list):
        for idx, item in enumerate(llm_turn_list):
            if isinstance(item, dict):
                t_idx = int(item.get("turn_index", idx))
                llm_turn_map[t_idx] = item

    emotion_turn_list = emotion_analysis.get("speaker_turns") or []
    emotion_turn_map = {}
    if isinstance(emotion_turn_list, list):
        for idx, item in enumerate(emotion_turn_list):
            if isinstance(item, dict):
                t_idx = int(item.get("turn_index", idx))
                emotion_turn_map[t_idx] = item

    base_turns = (
        acoustic_metrics.get("speaker_turns")
        or emotion_turn_list
        or transcript_data.get("speaker_turns")
        or []
    )

    merged_turns = []
    for idx, turn in enumerate(base_turns):
        if not isinstance(turn, dict):
            continue
        t_idx = int(turn.get("turn_index", idx))
        em_info = emotion_turn_map.get(t_idx, {})
        llm_info = llm_turn_map.get(t_idx, {})

        merged_turns.append({
            "session_id": session_id,
            "turn_index": t_idx,
            "speaker": str(turn.get("speaker", f"Speaker {(idx % 2) + 1}")),
            "start_ms": int(turn.get("start_ms", 0)),
            "end_ms": int(turn.get("end_ms", 0)),
            "text": str(turn.get("text", "")),
            "confidence": float(turn.get("confidence", 0.0)),
            "acoustic_emotion": str(
                turn.get("acoustic_emotion")
                or em_info.get("acoustic_emotion")
                or "Calm"
            ),
            "lexical_sentiment": str(llm_info.get("lexical_sentiment", "Neutral")),
            "has_subtext_conflict": bool(llm_info.get("has_subtext_conflict", False)),
            "subtext_reasoning": str(llm_info.get("subtext_reasoning", "")),
        })

    merged_turns.sort(key=lambda t: t["turn_index"])
    created_at = datetime.now(timezone.utc).isoformat()

    complete_session = {
        "session_id": session_id,
        "title": title,
        "category": category,
        "source_type": source_type,
        "transcript": transcript,
        "duration_ms": duration_ms,
        "silence_ms": silence_ms,
        "speech_ms": speech_ms,
        "clarity_score": clarity_score,
        "dominant_emotion": dominant_emotion,
        "emotion_distribution": emotion_distribution,
        "transcript_summary": transcript_summary,
        "subtext_insight": subtext_insight,
        "overall_sentiment": overall_sentiment,
        "polarity_score": polarity_score,
        "created_at": created_at,
        "speaker_turns": merged_turns,
    }

    return {
        "complete_session": complete_session,
    }


def save_to_mongodb(args):
    import copy
    import json
    import os

    db_name = args[0] if len(args) > 0 else None
    master_name = args[1] if len(args) > 1 else None
    document = args[2] if len(args) > 2 else None

    if isinstance(db_name, list):
        db_name = db_name[0] if db_name else None
    if isinstance(master_name, list):
        master_name = master_name[0] if master_name else None
    if isinstance(document, list):
        document = document[0] if document else None

    if isinstance(document, str):
        try:
            document = json.loads(document)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON document for MongoDB persistence: {exc}")

    if not isinstance(document, dict) or not document:
        raise ValueError("document must be a non-empty dictionary.")

    resolved_db_name = (
        str(db_name).strip()
        if db_name and str(db_name).strip().lower() not in ("unresolved", "none", "")
        else os.environ.get("MONGODB_DB_NAME", "")
    )
    if not resolved_db_name:
        raise ValueError("Database name is required in args[0] or MONGODB_DB_NAME environment variable.")

    sessions_collection_name = (
        str(master_name).strip()
        if master_name and str(master_name).strip().lower() not in ("unresolved", "none", "")
        else "audio_sessions"
    )
    turns_collection_name = "speaker_turns"

    mongo_uri = os.environ.get("MONGODB_URI") or os.environ.get("MONGO_URI")
    if not mongo_uri:
        raise ValueError("MONGODB_URI environment variable is not configured.")

    try:
        from pymongo import MongoClient
    except ImportError as exc:
        raise ValueError(f"pymongo is required to persist documents to MongoDB: {exc}")

    session_doc = copy.deepcopy(document)
    speaker_turns = session_doc.pop("speaker_turns", [])
    session_id = session_doc.get("session_id")

    client = MongoClient(mongo_uri)
    try:
        db = client[resolved_db_name]
        sessions_col = db[sessions_collection_name]
        turns_col = db[turns_collection_name]

        insert_result = sessions_col.insert_one(session_doc)
        inserted_id = str(insert_result.inserted_id)

        if isinstance(speaker_turns, list) and speaker_turns:
            turn_docs = []
            for idx, turn in enumerate(speaker_turns):
                if not isinstance(turn, dict):
                    continue
                t_doc = copy.deepcopy(turn)
                t_doc["session_id"] = session_id
                t_doc["turn_index"] = int(t_doc.get("turn_index", idx))
                turn_docs.append(t_doc)
            if turn_docs:
                turns_col.insert_many(turn_docs)
    finally:
        client.close()

    return {
        "inserted_id": inserted_id,
    }
