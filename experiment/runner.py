import sys
import os
import json
import argparse
import subprocess
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    INSTANCES, VAL_BINARY, RESULTS_DIR, MODEL_NAME, MAX_CORRECTION_ROUNDS,
)
from llm_utils_patched import send_query_gpt56luna


def ensure_dirs():
    os.makedirs(os.path.join(RESULTS_DIR, "baseline"), exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "llm_modulo"), exist_ok=True)


BLOCKSDATA = {
    "domain_name": "blocksworld_hard",
    "encoded_objects": {
        "a": "red block", "b": "blue block", "c": "orange block",
        "d": "yellow block", "e": "white block", "f": "magenta block",
        "g": "black block", "h": "cyan block", "i": "green block",
        "j": "violet block", "k": "silver block", "l": "gold block",
        "m": "bronze block", "n": "copper block", "o": "steel block",
        "p": "platinum block",
    },
    "actions": {
        "pick-up": "pick up the {}",
        "put-down": "put down the {}",
        "stack": "stack the {} on top of the {}",
        "unstack": "unstack the {} from on top of the {}",
    },
    "predicates": {
        "ontable": "the {} is on the table",
        "clear": "the {} is clear",
        "handempty": "the hand is empty",
        "holding": "the hand is currently holding {}",
        "on": "the {} is on top of the {}",
    },
}


def get_action_text(action, data):
    pred = action.split("_")
    objs = [data["encoded_objects"][j] for j in pred[1:]]
    return data["actions"][pred[0]].format(*objs)


def get_state_translation(state, data):
    state_text = []
    for i in sorted(state):
        pred = i.split("_")
        objs = [data["encoded_objects"][j] for j in pred[1:]]
        try:
            state_text.append(data["predicates"][pred[0]].format(*objs))
        except KeyError:
            pass
    if len(state_text) > 1:
        return ", ".join(state_text[:-1]) + f" and {state_text[-1]}"
    elif len(state_text) == 1:
        return state_text[0]
    return ""


def reformat_feedback(feedback):
    unmet_precond = []
    unmet_goal = []
    precond = False
    goal = False
    for line in feedback:
        line = line.strip()
        if "unsatisfied precondition" in line:
            precond = True
            goal = False
            unmet_precond.append(
                f'Time step: {line.split(" ")[-1]}\nAction: {line[line.find("("):line.find(")")+1]}\nUnsatisfied Precondition:\n'
            )
            continue
        elif "goal is not satisfied" in line:
            goal = True
            precond = False
            unmet_goal.append("There are unmet goal condition(s):\n")
            continue
        if precond and line:
            is_false = "false" in line
            if "Follow each of:" in line:
                line = line.replace("Follow each of:", "and")
            elif "Follow one of:" in line:
                line = line.replace("Follow one of:", "or")
            if "and (Set" in line:
                line = line.replace("and (Set ", "").replace(" to true)", "").replace(" to false)", "")
            elif "(Set" in line:
                line = line.replace("(Set ", "").replace(" to true)", "").replace(" to false)", "")
            if is_false:
                line = f"(not {line})"
            unmet_precond.append(line)
        elif goal and line:
            if "Follow each of:" in line:
                line = line.replace("Follow each of:", "and")
            elif "Follow one of:" in line:
                line = line.replace("Follow one of:", "or")
            if "and (Set" in line:
                line = line.replace("and (Set ", "").replace(" to true)", "").replace(" to false)", "")
            elif "(Set" in line:
                line = line.replace("(Set ", "").replace(" to true)", "").replace(" to false)", "")
            unmet_goal.append(line)
    return unmet_precond, unmet_goal


def get_val_error_message(unmet_precond, unmet_goal, data, pddl=False):
    error_message = ""
    if unmet_goal:
        is_joint = "and" in unmet_goal[1]
        first_predicate = 2 if is_joint else 1
        last_predicate = len(unmet_goal) - 1 if is_joint else 2
        predicates = unmet_goal[first_predicate:last_predicate]
        error_message += (
            " These are the unmet goal conditions:\n" if len(predicates) > 1
            else " This is the unmet goal condition:\n"
        )
    elif unmet_precond:
        timestep = unmet_precond[0].split("\n")[0].split(" ")[-1]
        if not pddl:
            action = unmet_precond[0].split("(")[1].split(")")[0].replace(" ", "_")
        else:
            action = unmet_precond[0].split("(")[1].split(")")[0]
        is_joint = "(and" in unmet_precond[1]
        first_predicate = 2 if is_joint else 1
        last_predicate = len(unmet_precond) - 1 if is_joint else 2
        predicates = unmet_precond[first_predicate:last_predicate]
        error_message += (
            f" The following action at step {timestep} has unmet preconditions:\n" if len(predicates) > 1
            else f"The following action at step {timestep} has an unmet precondition:\n"
        )
        if not pddl:
            error_message += get_action_text(action, data) + "\n"
        else:
            error_message += action + "\n"
        error_message += (
            "The unmet preconditions are:\n" if len(predicates) > 1
            else "The unmet precondition is:\n"
        )
    else:
        return ""
    if not pddl:
        error_message += get_state_translation(
            map(lambda p: p.strip("()").replace(" ", "_"), predicates), data
        )
    else:
        error_message += ", ".join(predicates[:-1]) + f" and {predicates[-1]}"
    return error_message


def get_validation_message(val_message, data, feedback_type=1, pddl=False, val_validator=True):
    if val_validator and feedback_type == 2:
        return "ERROR: Full error message not supported with VAL.", ""
    unmet_precond = val_message["unmet_info"]["unmet_precond"]
    unmet_goal = val_message["unmet_info"]["unmet_goal"]
    error_message = "The above plan is invalid."
    if feedback_type == 0:
        return error_message, ""
    if val_validator and feedback_type == 1:
        return error_message, get_val_error_message(unmet_precond, unmet_goal, data, pddl)
    return error_message, ""


def build_prompt(domain_file, instance_path):
    with open(domain_file, "r") as f:
        domain_text = f.read()
    with open(instance_path, "r") as f:
        problem_text = f.read()
    problem_text = "(define" + problem_text.split("(define")[1][:-1].strip() + "\n)"
    prompt = (
        "The following is a PDDL specification of a planning problem. "
        "The first part, under the heading [DOMAIN], is the domain file. "
        "The second part, under the heading [QUERY PROBLEM], is the problem file. "
        "Using this information, which is correct, and no further assumptions, "
        "find a plan which, when run from the specified initial state, "
        "satisfies the specified goal. Provide your answer as a sequence of "
        "actions in PDDL format. An action ACTION which acts on two objects "
        "OBJ1 and OBJ2 would be written (ACTION OBJ1 OBJ2). "
        "Do not provide anything else in your answer.\n"
    )
    prompt += "[DOMAIN]\n" + domain_text.strip() + "\n\n"
    prompt += "[QUERY PROBLEM]\n" + problem_text.strip() + "\n\n[PLAN]"
    return prompt


def parse_plan(raw_output):
    lines = []
    for line in raw_output.split("\n"):
        line = line.strip()
        if line.startswith("(") and "()" not in line:
            lines.append(line.lower())
    return "\n".join(lines)


def save_plan(plan_text, plan_file):
    with open(plan_file, "w") as f:
        f.write(plan_text)


def validate_plan(domain_file, instance_path, plan_file):
    cmd = [VAL_BINARY, "-v", domain_file, instance_path, plan_file]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        output = result.stdout + result.stderr
    except subprocess.TimeoutExpired:
        return {
            "validation_info": {"is_valid_plan": False},
            "validation_message": "VAL timed out",
            "unmet_info": {"unmet_precond": [], "unmet_goal": []},
        }
    plan_valid = "Plan valid" in output
    feedback = []
    repair = False
    for line in output.split("\n"):
        if "Plan Repair" in line:
            repair = True
            continue
        if "Failed plans" in line:
            repair = False
        if repair and line.strip():
            feedback.append(line.strip())
    unmet_precond, unmet_goal = reformat_feedback(feedback)
    return {
        "validation_info": {"is_valid_plan": plan_valid},
        "validation_message": "\n".join(unmet_goal) if unmet_goal else "\n".join(unmet_precond),
        "unmet_info": {"unmet_precond": unmet_precond, "unmet_goal": unmet_goal},
    }


def build_feedback(val_dict, feedback_type=1):
    if val_dict["validation_info"]["is_valid_plan"]:
        return "The plan is valid."
    verification, critique = get_validation_message(
        val_dict, BLOCKSDATA, feedback_type=feedback_type, pddl=True, val_validator=True,
    )
    feedback = verification
    if critique:
        feedback += " " + critique
    feedback += (
        "\nProvide your revised plan as a sequence of actions in PDDL format. "
        "An action ACTION which acts on two objects OBJ1 and OBJ2 "
        "would be written (ACTION OBJ1 OBJ2). "
        "Do not provide anything else in your answer.\n\n[PLAN]"
    )
    return feedback


def log_attempt(results_file, entry):
    with open(results_file, "a") as f:
        f.write(json.dumps(entry) + "\n")


def run_instance(domain_file, instance_dir, instance_id, label, dry_run=False):
    instance_path = os.path.join(instance_dir, f"instance-{instance_id}.pddl")
    key = f"{label}_{instance_id}"

    baseline_file = os.path.join(RESULTS_DIR, "baseline", f"{key}.jsonl")
    modulo_file = os.path.join(RESULTS_DIR, "llm_modulo", f"{key}.jsonl")

    baseline_plan_path = os.path.join(RESULTS_DIR, "baseline", f"plan-{key}.txt")
    modulo_plan_path = os.path.join(RESULTS_DIR, "llm_modulo", f"plan-{key}.txt")

    print(f"\n{'='*50}")
    print(f"INSTANCE {key}")
    print(f"{'='*50}")

    prompt = build_prompt(domain_file, instance_path)

    base_entry = {
        "instance_key": key,
        "instance_id": instance_id,
        "label": label,
        "domain_file": domain_file,
        "timestamp": datetime.now().isoformat(),
        "prompt": prompt,
    }

    if dry_run:
        print(f"  [DRY-RUN] Would send prompt ({len(prompt)} chars)")
        print(f"  [DRY-RUN] Prompt preview: {prompt[:200]}...")
        return

    # --- Shared first attempt ---
    raw_output, messages, ctx_hit, time_taken, sent_msgs, null_resp = send_query_gpt56luna(prompt)
    total_api_calls = 1

    first_attempt = dict(base_entry)
    first_attempt["attempt"] = 1
    first_attempt["raw_output"] = raw_output
    first_attempt["time_taken_s"] = time_taken
    first_attempt["context_window_hit"] = ctx_hit
    first_attempt["null_response"] = null_resp

    if null_resp or ctx_hit:
        first_attempt["parsed_plan"] = ""
        first_attempt["valid"] = False
        first_attempt["api_calls"] = 1
        first_attempt["condition"] = "baseline"
        log_attempt(baseline_file, first_attempt)
        first_attempt["condition"] = "llm_modulo"
        log_attempt(modulo_file, first_attempt)
        print(f"  BASELINE: FAIL (null_resp={null_resp}, ctx_hit={ctx_hit})")
        print(f"  LLM-MODULO: FAIL (null_resp={null_resp}, ctx_hit={ctx_hit})")
        return

    parsed_plan = parse_plan(raw_output)
    save_plan(parsed_plan, baseline_plan_path)
    save_plan(parsed_plan, modulo_plan_path)
    first_attempt["parsed_plan"] = parsed_plan

    val_dict = validate_plan(domain_file, instance_path, baseline_plan_path)
    first_attempt["validator_result"] = val_dict["validation_info"]["is_valid_plan"]
    first_attempt["validator_message"] = val_dict["validation_message"]
    first_attempt["valid"] = val_dict["validation_info"]["is_valid_plan"]
    first_attempt["api_calls"] = total_api_calls

    # Log baseline (single attempt)
    base_only = dict(first_attempt)
    base_only["condition"] = "baseline"
    log_attempt(baseline_file, base_only)
    print(f"  BASELINE: {'VALID' if first_attempt['valid'] else 'INVALID'} (1 call, {time_taken:.1f}s)")

    if first_attempt["valid"]:
        # Also log to modulo (shared success)
        mod_only = dict(first_attempt)
        mod_only["condition"] = "llm_modulo"
        log_attempt(modulo_file, mod_only)
        print(f"  LLM-MODULO: VALID (shared 1st attempt, 1 call)")
        return

    # --- Modulo feedback loop (starts at attempt 2) ---
    log_attempt(modulo_file, dict(first_attempt, condition="llm_modulo"))

    feedback_prompt = build_feedback(val_dict, feedback_type=1)

    for attempt in range(2, MAX_CORRECTION_ROUNDS + 2):
        mod_entry = dict(base_entry)
        mod_entry["condition"] = "llm_modulo"
        mod_entry["attempt"] = attempt
        mod_entry["timestamp"] = datetime.now().isoformat()

        raw_output, messages, ctx_hit, time_taken, sent_msgs, null_resp = send_query_gpt56luna(
            feedback_prompt, messages
        )
        total_api_calls += 1
        mod_entry["raw_output"] = raw_output
        mod_entry["time_taken_s"] = time_taken
        mod_entry["context_window_hit"] = ctx_hit
        mod_entry["null_response"] = null_resp

        if null_resp or ctx_hit:
            mod_entry["parsed_plan"] = ""
            mod_entry["valid"] = False
            mod_entry["api_calls"] = total_api_calls
            log_attempt(modulo_file, mod_entry)
            print(f"  LLM-MODULO attempt {attempt}: FAIL (null_resp={null_resp}, ctx_hit={ctx_hit})")
            return

        parsed_plan = parse_plan(raw_output)
        save_plan(parsed_plan, modulo_plan_path)
        mod_entry["parsed_plan"] = parsed_plan

        val_dict = validate_plan(domain_file, instance_path, modulo_plan_path)
        mod_entry["validator_result"] = val_dict["validation_info"]["is_valid_plan"]
        mod_entry["validator_message"] = val_dict["validation_message"]
        mod_entry["valid"] = val_dict["validation_info"]["is_valid_plan"]

        status = "VALID" if mod_entry["valid"] else "INVALID"
        print(f"  LLM-MODULO attempt {attempt}: {status} ({time_taken:.1f}s)")

        if mod_entry["valid"]:
            mod_entry["api_calls"] = total_api_calls
            log_attempt(modulo_file, mod_entry)
            print(f"  LLM-MODULO: SOLVED in {attempt} attempts, {total_api_calls} API calls")
            return

        feedback_prompt = build_feedback(val_dict, feedback_type=1)
        mod_entry["validator_feedback"] = feedback_prompt
        print(f"  Feedback: {feedback_prompt[:100]}...")
        log_attempt(modulo_file, mod_entry)

    print(f"  LLM-MODULO: FAILED after {MAX_CORRECTION_ROUNDS + 1} attempts")


def main():
    parser = argparse.ArgumentParser(description="LLM-Modulo vs Baseline (shared first attempt)")
    parser.add_argument("--dry-run", action="store_true", help="Build prompts and print, no API calls")
    args = parser.parse_args()
    ensure_dirs()

    print(f"Model: {MODEL_NAME}")
    print(f"Instances: {len(INSTANCES)}")
    print(f"Dry run: {args.dry_run}")
    print(f"Max correction rounds (after first attempt): {MAX_CORRECTION_ROUNDS}")
    print()

    for domain_file, instance_dir, instance_id, label in INSTANCES:
        run_instance(domain_file, instance_dir, instance_id, label, dry_run=args.dry_run)

    print("\nDone.")


if __name__ == "__main__":
    main()
