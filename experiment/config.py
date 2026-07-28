import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LLM_PLANNING = os.path.join(ROOT, "LLMs-Planning", "llm_planning_analysis")

DOMAIN_FILE = os.path.join(LLM_PLANNING, "instances", "blocksworld_hard", "generated_domain.pddl")
INSTANCE_DIR = os.path.join(LLM_PLANNING, "instances", "blocksworld_hard", "generated")

MYSTERY_DOMAIN = os.path.join(LLM_PLANNING, "instances", "blocksworld", "mystery", "generated_domain.pddl")
MYSTERY_INSTANCES = os.path.join(LLM_PLANNING, "instances", "blocksworld", "mystery", "generated_basic")

VAL_BINARY = os.path.join(ROOT, "LLMs-Planning", "planner_tools", "VAL", "validate")

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

MODEL_NAME = "gpt-5.6-luna"

INSTANCES = [
    (DOMAIN_FILE, INSTANCE_DIR, 6, "hard_len30"),
    (DOMAIN_FILE, INSTANCE_DIR, 17, "hard_len30"),
    (DOMAIN_FILE, INSTANCE_DIR, 28, "hard_len30"),
    (DOMAIN_FILE, INSTANCE_DIR, 39, "hard_len30"),
    (DOMAIN_FILE, INSTANCE_DIR, 50, "hard_len30"),
    (DOMAIN_FILE, INSTANCE_DIR, 61, "hard_len30"),
    (DOMAIN_FILE, INSTANCE_DIR, 72, "hard_len30"),
    (DOMAIN_FILE, INSTANCE_DIR, 83, "hard_len30"),
    (DOMAIN_FILE, INSTANCE_DIR, 94, "hard_len30"),
    (DOMAIN_FILE, INSTANCE_DIR, 105, "hard_len30"),
    (DOMAIN_FILE, INSTANCE_DIR, 11, "hard_len40"),
    (DOMAIN_FILE, INSTANCE_DIR, 22, "hard_len40"),
    (DOMAIN_FILE, INSTANCE_DIR, 33, "hard_len40"),
    (DOMAIN_FILE, INSTANCE_DIR, 44, "hard_len40"),
    (DOMAIN_FILE, INSTANCE_DIR, 55, "hard_len40"),
    (DOMAIN_FILE, INSTANCE_DIR, 66, "hard_len40"),
    (DOMAIN_FILE, INSTANCE_DIR, 77, "hard_len40"),
    (DOMAIN_FILE, INSTANCE_DIR, 88, "hard_len40"),
    (DOMAIN_FILE, INSTANCE_DIR, 99, "hard_len40"),
    (DOMAIN_FILE, INSTANCE_DIR, 110, "hard_len40"),
    (MYSTERY_DOMAIN, MYSTERY_INSTANCES, 445, "mystery"),
    (MYSTERY_DOMAIN, MYSTERY_INSTANCES, 451, "mystery"),
    (MYSTERY_DOMAIN, MYSTERY_INSTANCES, 457, "mystery"),
    (MYSTERY_DOMAIN, MYSTERY_INSTANCES, 463, "mystery"),
    (MYSTERY_DOMAIN, MYSTERY_INSTANCES, 469, "mystery"),
    (MYSTERY_DOMAIN, MYSTERY_INSTANCES, 475, "mystery"),
    (MYSTERY_DOMAIN, MYSTERY_INSTANCES, 481, "mystery"),
    (MYSTERY_DOMAIN, MYSTERY_INSTANCES, 487, "mystery"),
    (MYSTERY_DOMAIN, MYSTERY_INSTANCES, 493, "mystery"),
    (MYSTERY_DOMAIN, MYSTERY_INSTANCES, 499, "mystery"),
]

MAX_CORRECTION_ROUNDS = 5
