import json
from datetime import datetime, timezone
from pathlib import Path

from app.agent.agent_builder import run_agent
from app.config import PROJECT_ROOT, REPORT_DIR
from app.logging_config import configure_logging

DATASET = PROJECT_ROOT / "datasets" / "rag_evaluation" / "test_cases.json"


def main():
    configure_logging()
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    results = []

    for case in cases:
        print(f"Running {case['id']}: {case['question']}")
        try:
            output = run_agent(
                case["question"],
                session_id=f"evaluation-{case['id']}",
            )
            tool_names = [call["name"] for call in output["tool_calls"]]
            retrieved_text = " ".join(
                item.get("content", "") for item in output["tool_results"]
            )
            expected_source = case.get("expected_source")
            source_observed = (
                expected_source is None
                or expected_source.lower() in retrieved_text.lower()
            )
            results.append({
                "test_id": case["id"],
                "question": case["question"],
                "answer": output["answer"],
                "tool_calls": output["tool_calls"],
                "tool_names": tool_names,
                "plan": output.get("plan", []),
                "retrieved_context": output.get("retrieved_context", []),
                "trace_id": output.get("trace_id"),
                "span_id": output.get("span_id"),
                "source_observed_in_tool_output": source_observed,
                "status": "PASS" if output["answer"] else "FAIL",
                "error": None,
            })
        except Exception as exc:
            results.append({
                "test_id": case["id"],
                "question": case["question"],
                "answer": "",
                "tool_calls": [],
                "tool_names": [],
                "source_observed_in_tool_output": False,
                "status": "ERROR",
                "error": f"{type(exc).__name__}: {exc}",
            })

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total": len(results),
        "passed": sum(item["status"] == "PASS" for item in results),
        "failed": sum(item["status"] == "FAIL" for item in results),
        "errors": sum(item["status"] == "ERROR" for item in results),
        "results": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORT_DIR / "baseline_evaluation.json"
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "total": report["total"],
        "passed": report["passed"],
        "failed": report["failed"],
        "errors": report["errors"],
        "report": str(output_path),
    }, indent=2))


if __name__ == "__main__":
    main()
