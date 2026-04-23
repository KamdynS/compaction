"""
Generate synthetic Multi-turn Fact Tracking dataset.

Per TASK_DESIGN.md:
- 10-20 turns per trajectory
- Three turn types: fact injection, filler, probe
- Ground-truth answer key for each probe
- 30 trajectories for pilot
"""

import json
import random
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Literal
from pathlib import Path

# Controlled vocabularies for generating facts
PROJECT_NAMES = [
    "Quillwind", "Starforge", "Nimbus", "Vortex", "Cascade",
    "Helix", "Prism", "Vertex", "Nexus", "Quantum",
    "Aurora", "Zenith", "Eclipse", "Horizon", "Catalyst",
]

REGIONS = [
    "us-east-1", "us-east-2", "us-west-1", "us-west-2",
    "eu-west-1", "eu-central-1", "ap-southeast-1", "ap-northeast-1",
]

DATABASES = [
    "PostgreSQL 16", "PostgreSQL 15", "MySQL 8.0", "MongoDB 7",
    "Redis 7", "DynamoDB", "Cassandra 4", "CockroachDB",
]

PERSON_NAMES = [
    "Maria Chen", "James Wilson", "Elena Rodriguez", "Alex Kim",
    "Sarah Johnson", "Michael Brown", "Lisa Wang", "David Lee",
    "Emma Thompson", "Robert Garcia", "Jennifer Martinez", "Chris Taylor",
]

FRAMEWORKS = [
    "FastAPI", "Django", "Flask", "Express", "Spring Boot",
    "Rails", "Next.js", "NestJS", "Phoenix", "ASP.NET",
]

VERSIONS = ["1.0", "1.5", "2.0", "2.1", "3.0", "3.5", "4.0"]

UPTIME_TARGETS = ["99.9%", "99.95%", "99.99%", "99.5%"]

CONNECTION_LIMITS = ["5k", "10k", "25k", "50k", "100k"]

# Filler question topics (fact-free)
FILLER_TOPICS = [
    "What are the tradeoffs between SQL and NoSQL databases for a small team?",
    "How should we approach error handling in distributed systems?",
    "What's a good strategy for API versioning?",
    "Can you explain the CAP theorem briefly?",
    "What are some best practices for logging in production?",
    "How do microservices communicate in an event-driven architecture?",
    "What's the difference between horizontal and vertical scaling?",
    "Should we use containers or VMs for deployment?",
    "What's a good approach to database migrations?",
    "How can we implement feature flags effectively?",
    "What are the benefits of infrastructure as code?",
    "How should we handle secrets management?",
    "What's the best way to monitor application performance?",
    "Can you explain blue-green deployments?",
    "What are circuit breakers in microservices?",
]


@dataclass
class Fact:
    """A single fact that can be probed."""
    category: str  # e.g., "project_name", "region", "database"
    key: str       # Human-readable key, e.g., "deployment region"
    value: str     # The actual value, e.g., "us-east-2"
    turn_injected: int  # Turn where this fact was introduced


@dataclass
class Turn:
    """A single turn in the conversation."""
    turn_idx: int
    turn_type: Literal["fact_injection", "filler", "probe"]
    user_text: str
    # For probes: which fact is being probed
    probe_fact_category: str = ""
    probe_expected_answer: str = ""
    # For fact injection: list of facts introduced
    facts_introduced: List[Dict] = None


@dataclass
class Trajectory:
    """A complete conversation trajectory."""
    trajectory_id: int
    num_turns: int
    turns: List[Turn]
    all_facts: List[Fact]


def generate_fact_injection_turn(turn_idx: int, existing_facts: List[Fact]) -> Turn:
    """Generate a turn that introduces new facts."""
    # Pick 1-3 facts to introduce
    num_facts = random.randint(1, 3)
    new_facts = []
    text_parts = []

    # Generate project name if not exists
    if not any(f.category == "project" for f in existing_facts):
        project = random.choice(PROJECT_NAMES)
        new_facts.append(Fact("project", "project name", project, turn_idx))
        text_parts.append(f"I'm working on a project called {project}")

    # Generate other facts
    possible_facts = []

    if not any(f.category == "region" for f in existing_facts):
        region = random.choice(REGIONS)
        possible_facts.append(
            (Fact("region", "deployment region", region, turn_idx),
             f"The deployment region is {region}")
        )

    if not any(f.category == "database" for f in existing_facts):
        db = random.choice(DATABASES)
        possible_facts.append(
            (Fact("database", "database", db, turn_idx),
             f"We're using {db} as the database")
        )

    if not any(f.category == "lead" for f in existing_facts):
        lead = random.choice(PERSON_NAMES)
        possible_facts.append(
            (Fact("lead", "team lead", lead, turn_idx),
             f"The team lead is {lead}")
        )

    if not any(f.category == "framework" for f in existing_facts):
        fw = random.choice(FRAMEWORKS)
        possible_facts.append(
            (Fact("framework", "API framework", fw, turn_idx),
             f"The API is built with {fw}")
        )

    if not any(f.category == "uptime" for f in existing_facts):
        uptime = random.choice(UPTIME_TARGETS)
        possible_facts.append(
            (Fact("uptime", "uptime target", uptime, turn_idx),
             f"We're targeting {uptime} uptime")
        )

    if not any(f.category == "connections" for f in existing_facts):
        conns = random.choice(CONNECTION_LIMITS)
        possible_facts.append(
            (Fact("connections", "connection limit", conns, turn_idx),
             f"We need to handle {conns} concurrent connections")
        )

    if not any(f.category == "version" for f in existing_facts):
        ver = random.choice(VERSIONS)
        possible_facts.append(
            (Fact("version", "API version", ver, turn_idx),
             f"We're on version {ver}")
        )

    # Select facts to add
    random.shuffle(possible_facts)
    for fact, text in possible_facts[:num_facts - len(new_facts)]:
        new_facts.append(fact)
        text_parts.append(text)

    # Combine into natural text
    user_text = ". ".join(text_parts) + "."

    return Turn(
        turn_idx=turn_idx,
        turn_type="fact_injection",
        user_text=user_text,
        facts_introduced=[asdict(f) for f in new_facts],
    ), new_facts


def generate_filler_turn(turn_idx: int) -> Turn:
    """Generate a filler turn (no facts)."""
    topic = random.choice(FILLER_TOPICS)
    return Turn(
        turn_idx=turn_idx,
        turn_type="filler",
        user_text=topic,
    )


def generate_probe_turn(turn_idx: int, facts: List[Fact], min_distance: int = 2) -> Turn:
    """Generate a probe turn that asks about a previously introduced fact."""
    # Find facts that are at least min_distance turns ago
    eligible_facts = [f for f in facts if turn_idx - f.turn_injected >= min_distance]

    if not eligible_facts:
        # Fall back to any fact
        eligible_facts = facts

    if not eligible_facts:
        # No facts to probe - generate filler instead
        return generate_filler_turn(turn_idx)

    fact = random.choice(eligible_facts)

    # Generate probe question
    probe_templates = {
        "project": [
            "What's the name of the project I mentioned?",
            "Remind me what project we're working on?",
            "What was the project called again?",
        ],
        "region": [
            "What deployment region did I mention?",
            "Which region are we deploying to?",
            "Remind me of the deployment region?",
        ],
        "database": [
            "What database are we using?",
            "Which database did I mention?",
            "What's our database again?",
        ],
        "lead": [
            "Who is the team lead?",
            "What's the team lead's name?",
            "Remind me who's leading the team?",
        ],
        "framework": [
            "What framework is the API using?",
            "Which framework did I mention for the API?",
            "What's the API built with?",
        ],
        "uptime": [
            "What uptime target did I mention?",
            "What's our uptime goal?",
            "What availability are we targeting?",
        ],
        "connections": [
            "How many concurrent connections do we need?",
            "What's the connection limit we discussed?",
            "How many connections did I mention?",
        ],
        "version": [
            "What version of the API are we on?",
            "What's the current version number?",
            "Which version did I mention?",
        ],
    }

    templates = probe_templates.get(fact.category, ["What was the {key} I mentioned?"])
    question = random.choice(templates).format(key=fact.key)

    return Turn(
        turn_idx=turn_idx,
        turn_type="probe",
        user_text=question,
        probe_fact_category=fact.category,
        probe_expected_answer=fact.value,
    )


def generate_trajectory(trajectory_id: int, num_turns: int = None) -> Trajectory:
    """Generate a complete conversation trajectory."""
    if num_turns is None:
        num_turns = random.randint(10, 16)  # 10-16 turns

    turns = []
    all_facts = []

    # Generate turns dynamically (not pre-planned)
    for turn_idx in range(num_turns):
        if turn_idx < 2:
            # First 2 turns: always inject facts
            turn, new_facts = generate_fact_injection_turn(turn_idx, all_facts)
            all_facts.extend(new_facts)
            turns.append(turn)
        elif len(all_facts) < 3:
            # Still need more facts
            turn, new_facts = generate_fact_injection_turn(turn_idx, all_facts)
            all_facts.extend(new_facts)
            turns.append(turn)
        else:
            # Mix of types - now we have facts to probe
            r = random.random()
            if r < 0.2:
                turn, new_facts = generate_fact_injection_turn(turn_idx, all_facts)
                all_facts.extend(new_facts)
                turns.append(turn)
            elif r < 0.4:
                turns.append(generate_filler_turn(turn_idx))
            else:
                # Probe - most common in later turns
                turns.append(generate_probe_turn(turn_idx, all_facts))

    return Trajectory(
        trajectory_id=trajectory_id,
        num_turns=len(turns),
        turns=turns,
        all_facts=[asdict(f) for f in all_facts],
    )


def generate_dataset(num_trajectories: int = 30, output_path: str = "dataset.json"):
    """Generate the full dataset."""
    trajectories = []

    for i in range(num_trajectories):
        traj = generate_trajectory(i)
        trajectories.append(asdict(traj))

    # Compute statistics
    total_turns = sum(t["num_turns"] for t in trajectories)
    total_probes = sum(
        1 for t in trajectories
        for turn in t["turns"]
        if turn["turn_type"] == "probe"
    )
    total_facts = sum(len(t["all_facts"]) for t in trajectories)

    dataset = {
        "metadata": {
            "num_trajectories": num_trajectories,
            "total_turns": total_turns,
            "total_probes": total_probes,
            "total_facts": total_facts,
            "avg_turns_per_trajectory": total_turns / num_trajectories,
            "avg_probes_per_trajectory": total_probes / num_trajectories,
        },
        "trajectories": trajectories,
    }

    # Save
    output_file = Path(output_path)
    with open(output_file, "w") as f:
        json.dump(dataset, f, indent=2)

    print(f"Generated dataset with {num_trajectories} trajectories")
    print(f"  Total turns: {total_turns}")
    print(f"  Total probes: {total_probes}")
    print(f"  Total facts: {total_facts}")
    print(f"  Saved to: {output_file}")

    return dataset


if __name__ == "__main__":
    random.seed(42)  # Reproducibility
    generate_dataset(30, "dataset.json")
