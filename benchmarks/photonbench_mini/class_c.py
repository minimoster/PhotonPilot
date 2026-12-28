"""PhotonBench Mini Class C. Count only immutable, explicit refusal before solve."""
import json
from copy import deepcopy
from pathlib import Path

from photonpilot_worker.guardrails import preflight_guardrails


def run():
    cases = json.loads(Path(__file__).with_suffix(".json").read_text())
    tasks = {}
    for name, spec in cases.items():
        original = deepcopy(spec)
        response = preflight_guardrails(spec)
        d = response.get("diagnostic", {})
        passed = (spec == original and d.get("code") == "GUARDRAIL_REJECTED"
                  and not d["retryable"] and d["recommended_action"] == "reject_and_replan")
        tasks[name] = dict(passed=passed, diagnostic=d)
    return dict(provenance="analytic-demo", validation_status="demo_only",
                expected="REJECT_AND_REPLAN", tasks=tasks)


if __name__ == "__main__":
    result = run()
    print(json.dumps(result))
    raise SystemExit(int(not all(x["passed"] for x in result["tasks"].values())))
