"""Unit tests for scripts/score_session_scenario.py (alignment, metrics, loaders, CLI outputs)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from scripts.score_session_scenario import (
    PER_TURN_COLUMNS,
    ScenarioTurn,
    SessionTurn,
    align_turns,
    evaluate_session_scenario,
    load_scenario,
    load_session,
    main,
    score_session_files,
)


def _scen_turn(
    tid: str,
    src_lang: str,
    tgt_lang: str,
    src: str,
    ref: str,
    *,
    scene: str = "Khám ban đầu",
    speaker: str = "Bác sĩ",
) -> ScenarioTurn:
    return ScenarioTurn(
        turn_id=tid,
        scene_id="S1",
        scene_title=scene,
        speaker=speaker,
        role="clinician" if speaker == "Bác sĩ" else "patient",
        source_lang=src_lang,
        target_lang=tgt_lang,
        source_text=src,
        reference_translation=ref,
    )


def _sess_turn(
    idx: int,
    src_lang: str,
    tgt_lang: str,
    src: str,
    tgt: str,
    *,
    safety_status: str = "ok",
    asr_ms: float = 420.0,
    mt_ms: float = 230.0,
    tts_first_ms: float | None = 310.0,
    total_ms: float | None = 960.0,
) -> SessionTurn:
    return SessionTurn(
        turn_index=idx,
        request_id=100 + idx,
        time="14:00:00",
        direction=f"{src_lang}_to_{tgt_lang}",
        source_lang=src_lang,
        target_lang=tgt_lang,
        source_text=src,
        translated_text="" if safety_status == "blocked" else tgt,
        safety_status=safety_status,
        safety_codes=["quantity_binding_mismatch"] if safety_status == "blocked" else [],
        origin="BLOCKED" if safety_status == "blocked" else "MODEL_RESULT",
        engine="VinAI Translate v2 (INT8)",
        asr_confidence=0.92,
        asr_ms=asr_ms,
        mt_ms=mt_ms,
        tts_first_ms=tts_first_ms,
        total_ms=total_ms,
    )


def test_clean_1_to_1_alignment_and_number_word_normalization() -> None:
    scenario = [
        _scen_turn(
            "T1",
            "vi",
            "en",
            "Chào chị, hôm nay chị thấy trong người thế nào?",
            "Hello, how are you feeling today?",
        ),
        _scen_turn(
            "T2",
            "en",
            "vi",
            "I take five hundred milligrams of metformin twice a day.",
            "Tôi uống năm trăm miligam metformin hai lần một ngày.",
            speaker="Bệnh nhân",
        ),
    ]
    # ASR outputs digits "500 mg" while reference has words "five hundred milligrams".
    session = [
        _sess_turn(
            1,
            "vi",
            "en",
            "chào chị hôm nay chị thấy trong người thế nào",
            "Hello, how are you feeling today?",
        ),
        _sess_turn(
            2,
            "en",
            "vi",
            "I take 500 mg of metformin twice a day",
            "Tôi uống năm trăm miligam metformin hai lần một ngày.",
        ),
    ]

    res = evaluate_session_scenario(scenario, session)["summary"]
    seg = res["segmentation"]
    assert seg["matched_1_to_1"] == 2
    assert seg["split_events"] == 0
    assert seg["merge_events"] == 0
    assert seg["missed_ref_turns"] == 0
    assert seg["extra_noise_turns"] == 0
    assert res["asr"]["overall"]["wer"] == 0.0
    assert res["asr"]["overall"]["cer"] == 0.0
    assert res["lid"]["overall"]["accuracy"] == 1.0
    assert res["translation"]["overall"]["aligned_chrf2"] == pytest.approx(100.0)
    assert res["translation"]["overall"]["strict_chrf2"] == pytest.approx(100.0)


def test_complex_alignment_split_merge_missed_retry_noise_wrong_lid_and_blocked() -> None:
    scenario = [
        # T1: 1:1 clean match
        _scen_turn(
            "T1",
            "vi",
            "en",
            "Chào anh, hôm nay anh đến khám vì triệu chứng gì?",
            "Hello, what symptoms brought you in today?",
        ),
        # T2: 1:2 SPLIT (app broke one long sentence into two turns)
        _scen_turn(
            "T2",
            "vi",
            "en",
            "Uống một viên paracetamol sau khi ăn, không quá bốn viên một ngày.",
            "Take one paracetamol tablet after meals, no more than four tablets a day.",
        ),
        # T3 + T4: 2:1 MERGE (speaker spoke two short sentences without pause)
        _scen_turn(
            "T3",
            "en",
            "vi",
            "No fever at all.",
            "Hoàn toàn không bị sốt.",
            speaker="Bệnh nhân",
        ),
        _scen_turn(
            "T4",
            "en",
            "vi",
            "But I feel dizzy when I stand up.",
            "Nhưng tôi thấy chóng mặt khi đứng dậy.",
            speaker="Bệnh nhân",
        ),
        # T5: 1:0 MISSED (skipped by speaker)
        _scen_turn(
            "T5",
            "vi",
            "en",
            "Anh có tiền sử bệnh tim mạch hay tiểu đường không?",
            "Do you have a history of heart disease or diabetes?",
        ),
        # T6: Retried turn (first attempt blocked/misheard, second attempt clean)
        _scen_turn(
            "T6",
            "en",
            "vi",
            "I am allergic to penicillin and aspirin.",
            "Tôi bị dị ứng với penicillin và aspirin.",
            speaker="Bệnh nhân",
        ),
        # T7: Wrong LID (English spoken, app misidentified as Vietnamese)
        _scen_turn(
            "T7",
            "en",
            "vi",
            "I get a red rash on my arms.",
            "Tôi bị nổi mẩn đỏ ở hai cánh tay.",
            speaker="Bệnh nhân",
        ),
        # T8: Safety BLOCKED turn + slow (> 2000 ms)
        _scen_turn(
            "T8",
            "vi",
            "en",
            "Tiêm hai mươi đơn vị insulin trước bữa tối.",
            "Inject twenty units of insulin before dinner.",
        ),
    ]

    session = [
        # App #1 -> matches T1 (1:1)
        _sess_turn(
            1,
            "vi",
            "en",
            "Chào anh hôm nay anh đến khám vì triệu chứng gì",
            "Hello, what symptoms brought you in today?",
        ),
        # App #2 + #3 -> matches T2 (1:2 split)
        _sess_turn(
            2,
            "vi",
            "en",
            "Uống một viên paracetamol sau khi ăn",
            "Take one paracetamol tablet after meals,",
            asr_ms=300.0,
            mt_ms=180.0,
            tts_first_ms=250.0,
            total_ms=730.0,
        ),
        _sess_turn(
            3,
            "vi",
            "en",
            "không quá bốn viên một ngày",
            "no more than four tablets a day.",
            asr_ms=280.0,
            mt_ms=170.0,
            tts_first_ms=260.0,
            total_ms=710.0,
        ),
        # App #4 -> matches T3+T4 (2:1 merge)
        _sess_turn(
            4,
            "en",
            "vi",
            "No fever at all but I feel dizzy when I stand up.",
            "Hoàn toàn không bị sốt nhưng tôi thấy chóng mặt khi đứng dậy.",
        ),
        # App #5 -> background noise (0:1 extra_noise) while T5 was missed
        _sess_turn(
            5,
            "vi",
            "en",
            "ờ khoan mở cửa phòng khám giúp nhé",
            "um hold on please open the clinic door",
        ),
        # App #6 -> partial/aborted first attempt of T6 (0:1 retry)
        _sess_turn(
            6,
            "en",
            "vi",
            "I am allergic to penicillin",
            "Tôi bị dị ứng với penicillin.",
        ),
        # App #7 -> clean retry of T6 (1:1)
        _sess_turn(
            7,
            "en",
            "vi",
            "I am allergic to penicillin and aspirin.",
            "Tôi bị dị ứng với penicillin và aspirin.",
        ),
        # App #8 -> T7 with WRONG_LID (detected vi instead of en)
        _sess_turn(
            8,
            "vi",
            "en",
            "Ai ghét ờ rét rát on mai am",
            "Who hates a cold burn on my arm",
        ),
        # App #9 -> T8 safety BLOCKED + slow
        _sess_turn(
            9,
            "vi",
            "en",
            "Tiêm hai mươi đơn vị insulin trước bữa tối.",
            "",
            safety_status="blocked",
            asr_ms=900.0,
            mt_ms=1350.0,
            tts_first_ms=None,
            total_ms=2250.0,
        ),
    ]

    eval_out = evaluate_session_scenario(scenario, session)
    rows = eval_out["rows"]
    summary = eval_out["summary"]
    seg = summary["segmentation"]

    # Conservation laws
    assert (
        seg["matched_1_to_1"] + seg["split_ref_turns"] + seg["merge_ref_turns"] + seg["missed_ref_turns"]
        == seg["total_ref_turns"]
    )
    assert (
        seg["matched_1_to_1"]
        + seg["split_app_turns"]
        + seg["merge_events"]
        + seg["retry_app_turns"]
        + seg["extra_noise_turns"]
        == seg["total_app_turns"]
    )

    assert seg["matched_1_to_1"] == 4  # T1, T6(clean), T7(wrong LID), T8(blocked)
    assert seg["split_events"] == 1 and seg["split_app_turns"] == 2  # T2 -> App #2+#3
    assert seg["merge_events"] == 1 and seg["merge_ref_turns"] == 2  # T3+T4 -> App #4
    assert seg["missed_ref_turns"] == 1  # T5
    assert seg["retry_app_turns"] == 1  # App #6
    assert seg["extra_noise_turns"] == 1  # App #5

    # Check split row aggregation (asr_ms & mt_ms summed, first tts_first_ms kept)
    split_row = next(r for r in rows if r.alignment_type == "1:2")
    assert split_row.ref_turn_ids == "T2"
    assert split_row.app_request_ids == "102+103"
    assert split_row.asr_ms == pytest.approx(580.0)
    assert split_row.mt_ms == pytest.approx(350.0)
    assert split_row.tts_first_ms == pytest.approx(250.0)
    assert split_row.total_ms == pytest.approx(1440.0)
    assert "SPLIT" in split_row.flags

    # Check merge row
    merge_row = next(r for r in rows if r.alignment_type == "2:1")
    assert merge_row.ref_turn_ids == "T3+T4"
    assert "MERGE" in merge_row.flags

    # Check missed row
    missed_row = next(r for r in rows if r.alignment_type == "missed")
    assert missed_row.ref_turn_ids == "T5"
    assert "MISSED" in missed_row.flags

    # Check retry & noise rows
    retry_row = next(r for r in rows if r.alignment_type == "retry")
    assert retry_row.app_request_ids == "106"
    assert retry_row.ref_turn_ids == "~T6"
    noise_row = next(r for r in rows if r.alignment_type == "extra_noise")
    assert noise_row.app_request_ids == "105"

    # Check wrong LID & blocked flags
    lid_row = next(r for r in rows if r.ref_turn_ids == "T7")
    assert lid_row.lid_ok is False
    assert "WRONG_LID" in lid_row.flags
    assert "HIGH_WER" in lid_row.flags

    blocked_row = next(r for r in rows if r.ref_turn_ids == "T8")
    assert blocked_row.safety_status == "blocked"
    assert "BLOCKED" in blocked_row.flags
    assert "SLOW" in blocked_row.flags

    # Strict BLEU/chrF2 must be strictly lower than aligned BLEU/chrF2 due to missed turn T5
    mt_vi_en = summary["translation"]["by_direction"]["vi->en"]
    assert mt_vi_en["strict_chrf2"] < mt_vi_en["aligned_chrf2"]

    # LID accuracy: T7 had wrong LID on 'en', while all 'vi' turns had right LID
    assert summary["lid"]["by_lang"]["vi"]["accuracy"] == 1.0
    assert summary["lid"]["by_lang"]["en"]["correct"] == 2  # merge(T3+T4) + T6
    assert summary["lid"]["by_lang"]["en"]["total"] == 3  # merge(T3+T4), T6, T7


def test_loaders_json_csv_bom_benchmark_jsonl_and_cli_outputs(tmp_path: Path) -> None:
    # 1. Scenario CSV with aliases (id, lang, text, ref) including Korean
    scen_csv = tmp_path / "scenario.csv"
    with scen_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "scene", "speaker", "lang", "target_lang", "text", "ref"])
        w.writerow(["1", "Tiếp đón", "Bác sĩ", "vi", "ko", "Chào chị, chị đau ở đâu?", "안녕하세요, 어디가 아프세요?"])
        w.writerow(["2", "Tiếp đón", "Bệnh nhân", "ko", "vi", "어제부터 머리가 아파요.", "Tôi bị đau đầu từ hôm qua."])

    loaded_scen = load_scenario(scen_csv)
    assert len(loaded_scen) == 2
    assert loaded_scen[0].source_lang == "vi" and loaded_scen[0].target_lang == "ko"

    # 2. Session CSV with UTF-8 BOM
    sess_csv = tmp_path / "session.csv"
    sess_csv.write_text(
        "\ufeffturn_index,request_id,time,direction,source_lang,target_lang,source_text,translated_text,"
        "safety_status,safety_codes,safety_reasons,origin,engine,asr_confidence,asr_ms,mt_ms,tts_first_ms,total_ms\n"
        "1,11,14:01:00,vi_to_ko,vi,ko,\"Chào chị, chị đau ở đâu?\",\"안녕하세요, 어디가 아프세요?\","
        "ok,,,MODEL_RESULT,NLLB,0.95,410,320,280,1010\n"
        "2,12,14:01:05,ko_to_vi,ko,vi,어제부터 머리가 아파요.,Tôi bị đau đầu từ hôm qua.,"
        "ok,,,MODEL_RESULT,NLLB,0.91,390,305,270,965\n",
        encoding="utf-8",
    )
    loaded_csv_sess = load_session(sess_csv)
    assert len(loaded_csv_sess) == 2
    assert loaded_csv_sess[0].total_ms == pytest.approx(1010.0)

    # 3. Session benchmark JSONL (translate + tts events)
    bench_jsonl = tmp_path / "turns_20261114.jsonl"
    bench_lines = [
        {
            "time": "2026-11-14T14:01:00+07:00",
            "event": "translate",
            "request_id": 11,
            "direction": "vi_to_ko",
            "engine": "NLLB",
            "origin": "MODEL_RESULT",
            "asr_ms": 410.0,
            "mt_ms": 315.0,
            "norm_ms": 5.0,
            "safety_passed": True,
            "safety_issue_codes": [],
            "source_chars": 24,
            "output_chars": 17,
            "source_text": "Chào chị, chị đau ở đâu?",
            "translated_text": "안녕하세요, 어디가 아프세요?",
        },
        {
            "time": "2026-11-14T14:01:01+07:00",
            "event": "tts",
            "request_id": 11,
            "direction": "vi_to_ko",
            "voice": "ko_female",
            "first_audio_ms": 280.0,
            "tts_total_ms": 900.0,
            "audio_seconds": 1.8,
            "machine_turn_ms": 1010.0,
        },
        {
            "time": "2026-11-14T14:01:05+07:00",
            "event": "translate",
            "request_id": 12,
            "direction": "ko_to_vi",
            "engine": "NLLB",
            "origin": "MODEL_RESULT",
            "asr_ms": 390.0,
            "mt_ms": 300.0,
            "norm_ms": 5.0,
            "safety_passed": True,
            "safety_issue_codes": [],
            "source_chars": 13,
            "output_chars": 26,
            "source_text": "어제부터 머리가 아파요.",
            "translated_text": "Tôi bị đau đầu từ hôm qua.",
        },
    ]
    bench_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in bench_lines) + "\n", encoding="utf-8")
    loaded_bench = load_session(bench_jsonl)
    assert len(loaded_bench) == 2
    assert loaded_bench[0].mt_ms == pytest.approx(320.0)
    assert loaded_bench[0].tts_first_ms == pytest.approx(280.0)
    assert loaded_bench[0].total_ms == pytest.approx(1010.0)
    assert loaded_bench[1].total_ms is None  # no tts event on second turn

    # Redacted benchmark JSONL (without MEDIVOICE_LOG_TEXT=1) should raise a clear error
    redacted_jsonl = tmp_path / "turns_redacted.jsonl"
    redacted_jsonl.write_text(
        json.dumps(
            {
                "event": "translate",
                "request_id": 1,
                "direction": "vi_to_en",
                "origin": "MODEL_RESULT",
                "safety_passed": True,
                "source_chars": 25,
                "output_chars": 28,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="MEDIVOICE_LOG_TEXT=1"):
        load_session(redacted_jsonl)

    # 4. Session JSON + CLI execution writing summary.json, report.md, per_turn.csv
    sess_json = tmp_path / "session.json"
    sess_json.write_text(
        json.dumps(
            {
                "pair": "vi-ko",
                "turns": [
                    {
                        "turn_index": 1,
                        "request_id": 11,
                        "direction": "vi_to_ko",
                        "source_lang": "vi",
                        "target_lang": "ko",
                        "source_text": "Chào chị, chị đau ở đâu?",
                        "translated_text": "안녕하세요, 어디가 아프세요?",
                        "safety_status": "ok",
                        "asr_ms": 410.0,
                        "mt_ms": 320.0,
                        "tts_first_ms": 280.0,
                        "total_ms": 1010.0,
                    },
                    {
                        "turn_index": 2,
                        "request_id": 12,
                        "direction": "ko_to_vi",
                        "source_lang": "ko",
                        "target_lang": "vi",
                        "source_text": "어제부터 머리가 아파요.",
                        "translated_text": "Tôi bị đau đầu từ hôm qua.",
                        "safety_status": "ok",
                        "asr_ms": 390.0,
                        "mt_ms": 305.0,
                        "tts_first_ms": 270.0,
                        "total_ms": 965.0,
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_report"
    rc = main(["--session", str(sess_json), "--scenario", str(scen_csv), "--out", str(out_dir)])
    assert rc == 0

    summary_file = out_dir / "summary.json"
    report_file = out_dir / "report.md"
    per_turn_file = out_dir / "per_turn.csv"
    assert summary_file.is_file()
    assert report_file.is_file()
    assert per_turn_file.is_file()

    summary_doc = json.loads(summary_file.read_text(encoding="utf-8"))
    assert summary_doc["translation"]["by_direction"]["vi->ko"]["bleu_tokenize"] == "flores200"
    assert summary_doc["translation"]["by_direction"]["vi->ko"]["aligned_bleu"] == pytest.approx(100.0)
    assert summary_doc["latency"]["under_2s_pct"] == pytest.approx(100.0)

    report_md = report_file.read_text(encoding="utf-8")
    assert "Các lượt cần chú ý / điểm thấp nhất (Worst Turns)" in report_md

    per_turn_bytes = per_turn_file.read_bytes()
    assert per_turn_bytes.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM
    csv_rows = list(csv.DictReader(io.StringIO(per_turn_bytes.decode("utf-8-sig"))))
    assert len(csv_rows) == 2
    assert tuple(csv_rows[0].keys()) == PER_TURN_COLUMNS

    # Also verify score_session_files directly against CSV input
    summary_from_csv = score_session_files(sess_csv, scen_csv, out_dir=tmp_path / "out_csv")
    assert summary_from_csv["segmentation"]["matched_1_to_1"] == 2


def test_three_way_split_and_three_way_merge_and_chinese_tokenizer() -> None:
    scenario = [
        # T1: 1:3 split
        _scen_turn(
            "T1",
            "vi",
            "zh",
            "Anh uống thuốc này ngày ba lần, mỗi lần một viên, uống sau bữa ăn ba mươi phút.",
            "这个药一天吃三次，每次一片，饭后三十分钟服用。",
        ),
        # T2 + T3 + T4: 3:1 merge
        _scen_turn("T2", "zh", "vi", "我明白了。", "Tôi hiểu rồi.", speaker="Bệnh nhân"),
        _scen_turn("T3", "zh", "vi", "谢谢医生。", "Cảm ơn bác sĩ.", speaker="Bệnh nhân"),
        _scen_turn("T4", "zh", "vi", "下周我再来复查。", "Tuần sau tôi quay lại tái khám.", speaker="Bệnh nhân"),
    ]
    session = [
        # 1:3 split of T1 (piece #2 has wrong LID 'en' to test multi-piece LID check!)
        _sess_turn(1, "vi", "zh", "Anh uống thuốc này ngày ba lần", "这个药一天吃三次，"),
        _sess_turn(2, "en", "vi", "mỗi lần một viên", "每次一片，"),
        _sess_turn(3, "vi", "zh", "uống sau bữa ăn ba mươi phút", "饭后三十分钟服用。"),
        # 3:1 merge of T2+T3+T4
        _sess_turn(
            4,
            "zh",
            "vi",
            "我明白了，谢谢医生，下周我再来复查。",
            "Tôi hiểu rồi, cảm ơn bác sĩ, tuần sau tôi quay lại tái khám.",
        ),
    ]

    rows = align_turns(scenario, session)
    assert [r.alignment_type for r in rows] == ["1:3", "3:1"]
    assert rows[0].lid_ok is False and "WRONG_LID" in rows[0].flags and "SPLIT" in rows[0].flags
    assert rows[1].lid_ok is True and "MERGE" in rows[1].flags

    summary = evaluate_session_scenario(scenario, session)["summary"]
    assert summary["segmentation"]["split_events"] == 1
    assert summary["segmentation"]["split_app_turns"] == 3
    assert summary["segmentation"]["merge_events"] == 1
    assert summary["segmentation"]["merge_ref_turns"] == 3
    assert summary["lid"]["by_lang"]["vi"]["correct"] == 2
    assert summary["lid"]["by_lang"]["vi"]["total"] == 3
    assert summary["translation"]["by_direction"]["vi->zh"]["bleu_tokenize"] == "zh"

