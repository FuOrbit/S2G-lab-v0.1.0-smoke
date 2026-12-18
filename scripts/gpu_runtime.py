"""In-memory hooks for the two pinned upstream inference modules only."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from extensions.confidence.policy import FIELDS, decide, score_batch


def adapt(source):
    # Fail closed if upstream changes. Never edit the shared upstream checkout.
    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Unexpected upstream code near {old!r}")
        source = source.replace(old, new)

    replace('device_map="auto"', 'device_map={"": "cuda:1"}')
    replace("suff_base_path,\n        torch_dtype=compute_dtype,",
            'suff_base_path, device_map={"": "cuda:0"},\n        torch_dtype=compute_dtype,')
    replace("loaded_model, loaded_gate_model = accelerator.prepare(loaded_model, loaded_gate_model)",
            'print("Answer and Judge devices:", loaded_model.device, loaded_gate_model.device)')
    replace(").to(accelerator.device)\n\n    with torch.no_grad():\n        outputs = gate_model_obj.generate(",
            ").to(gate_model_obj.device)\n\n    with torch.no_grad():\n        outputs = gate_model_obj.generate(")
    source = source.replace(".to(accelerator.device)", '.to("cuda:1")')
    replace("if sufficient or not isinstance(missing_facts, list):",
            "if (sufficient and threshold is None) or not isinstance(missing_facts, list):")
    replace("return verdicts, missing_facts_batch", """if threshold is None:
        scores = [{"Score Status": "disabled", "Score Seconds": 0.0} for _ in texts]
    else:
        scores = score_batch(gate_model_obj, gate_tokenizer_obj, inputs["input_ids"],
                             inputs["attention_mask"], outputs)
        for text, score in zip(texts, scores):
            parsed = safe_json_load(text.strip())
            if not isinstance(parsed, dict) or type(parsed.get("sufficient")) is not bool:
                score["Score Status"] = "invalid_json"
    return verdicts, missing_facts_batch, scores""")
    replace("verdicts, missing_facts_list = call_suff_gate_batch(",
            "started = clock()\n        verdicts, missing_facts_list, scores = call_suff_gate_batch(")
    replace("for i, verdict in enumerate(verdicts):", """records = []
        for i, verdict in enumerate(verdicts):
            verdicts[i], record = decide(verdict, scores[i], turn, max_turns,
                                          evidence_context_so_far[i], missing_facts_list[i],
                                          1.0, threshold)
            records.append(record)""")
    replace("sub_past_doc_ids = [all_past_doc_ids[i] for i in need_retrieve_idx]",
            """for idx, query in zip(need_retrieve_idx, sub_queries):
                if turn > 0:
                    records[idx]["Gap Fallback"] = query == batch_questions[idx]
            sub_past_doc_ids = [all_past_doc_ids[i] for i in need_retrieve_idx]""")
    replace('"Turn": turn + 1,', '''"Turn": turn + 1,
                    **records[i],
                    "Batch Seconds": clock() - started,''')
    return source


def load(module, source, threshold):
    module.__dict__.update(threshold=threshold, decide=decide, score_batch=score_batch,
                           clock=time.perf_counter)
    exec(compile(adapt(source.read_text(encoding="utf-8")), str(source), "exec"), module.__dict__)
    module.CSV_COLUMNS.extend([k for k in FIELDS if k != "P Calibrated"] + ["Decision Confidence"])
